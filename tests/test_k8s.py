import hashlib
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import download, k8s
from app.features import FeatureStoreError

EXAMPLES = Path(__file__).parent.parent / "examples"
BY_ENTITY = {"parameters": {"entity_id": "demo"}}


class FakeStore:
    rows = {"demo": [0.0] * 784, "other": [1.0] * 784, "broken": [1.0] * 3}

    async def get(self, entity_id):
        if entity_id == "down":
            raise FeatureStoreError("feature store error: OSError")
        return self.rows.get(entity_id)

    async def close(self):
        pass


def wait_ready(client):
    for _ in range(100):
        if client.get("/v2/health/ready").status_code == 200:
            return
        time.sleep(0.05)
    raise AssertionError("модель не загрузилась")


@pytest.fixture
def service(monkeypatch, model_path):
    monkeypatch.setattr(k8s, "RETRY_SECONDS", 0.05)
    monkeypatch.setattr(k8s.FeatureStore, "from_env", lambda: FakeStore())
    monkeypatch.setenv("MODEL_PATH", model_path)
    monkeypatch.setenv("MODEL_NAME", "from-config")
    with TestClient(k8s.app()) as client:
        wait_ready(client)
        yield client


def test_ready_only_after_model_appears(monkeypatch, tmp_path, model_path):
    target = tmp_path / "model.onnx"
    monkeypatch.setattr(k8s, "RETRY_SECONDS", 0.05)
    monkeypatch.setenv("MODEL_PATH", str(target))
    with TestClient(k8s.app()) as client:
        assert client.get("/v2/health/live").status_code == 200
        assert client.get("/v2/health/ready").status_code == 503
        assert client.post("/infer", content="{}").status_code == 503
        target.write_bytes(Path(model_path).read_bytes())
        wait_ready(client)


def test_name_comes_from_environment(service):
    assert service.get("/metadata").json()["model_name"] == "from-config"
    assert service.get("/v2/models/from-config").json()["name"] == "from-config"
    assert service.get("/v2/models/mnist-12").status_code == 404


def test_stable_infer_path_equals_protocol_path(service):
    raw = (EXAMPLES / "infer.json").read_bytes()
    short = service.post("/infer", content=raw)
    assert short.status_code == 200
    assert short.json() == service.post("/v2/models/from-config/infer", content=raw).json()


def test_answer_depends_on_stored_features(service):
    raw = (EXAMPLES / "infer-by-entity.json").read_bytes()
    demo = service.post("/infer", content=raw).json()
    other = service.post("/infer", json={"parameters": {"entity_id": "other"}}).json()
    assert demo["parameters"] == {"entity_id": "demo", "features_source": "database"}
    assert demo["outputs"][0]["data"] != other["outputs"][0]["data"]


def test_request_tensor_is_a_fallback_for_unknown_entity(service):
    tensor = json.loads((EXAMPLES / "infer.json").read_text())
    plain = service.post("/infer", json=tensor).json()["outputs"]
    stored = service.post("/infer", json=BY_ENTITY).json()["outputs"]
    known = service.post("/infer", json={**tensor, **BY_ENTITY}).json()
    unknown = service.post("/infer", json={**tensor, "parameters": {"entity_id": "new"}}).json()
    assert known["outputs"] == stored != plain
    assert unknown["outputs"] == plain
    assert unknown["parameters"]["features_source"] == "request"


@pytest.mark.parametrize("payload, status", [
    ({"parameters": {"entity_id": "absent"}}, 404),
    ({"parameters": {"entity_id": "down"}}, 503),
    ({"parameters": {"entity_id": "broken"}}, 500),
    ({"parameters": {"entity_id": "a\x00b"}}, 400),
    ({"parameters": {"entity_id": 1}}, 400),
    ({}, 400),
])
def test_entity_errors(service, payload, status):
    response = service.post("/infer", json=payload)
    assert response.status_code == status and "error" in response.json()


def test_download_checks_hash_and_does_not_repeat(monkeypatch, tmp_path):
    source, target = tmp_path / "source", tmp_path / "models" / "model.onnx"
    source.write_bytes(b"weights")
    monkeypatch.setenv("MODEL_URL", source.as_uri())
    monkeypatch.setenv("MODEL_PATH", str(target))

    monkeypatch.setenv("MODEL_SHA256", "0" * 64)
    with pytest.raises(SystemExit):
        download.main()
    assert not target.exists()

    monkeypatch.setenv("MODEL_SHA256", hashlib.sha256(b"weights").hexdigest())
    download.main()
    assert target.read_bytes() == b"weights"
    source.unlink()
    download.main()


def test_output_rounding(monkeypatch, service):
    raw = (EXAMPLES / "infer.json").read_bytes()
    exact = service.post("/infer", content=raw).json()["outputs"][0]["data"]
    monkeypatch.setattr("app.main.OUTPUT_DECIMALS", "3")
    rounded = service.post("/infer", content=raw).json()["outputs"][0]["data"]
    assert rounded == [round(v, 3) for v in exact]

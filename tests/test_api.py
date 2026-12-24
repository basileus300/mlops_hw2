import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from onnx.reference import ReferenceEvaluator

INFER = "/v2/models/mnist-12/infer"
FP32_MAX = float(np.finfo(np.float32).max)


def body(data=None, **override):
    tensor = {"name": "Input3", "shape": [1, 1, 28, 28], "datatype": "FP32",
              "data": [0.5] * 784 if data is None else data}
    return {"inputs": [{**tensor, **override}]}


def post(client, payload, url=INFER):
    raw = payload if isinstance(payload, (str, bytes)) else json.dumps(payload)
    return client.post(url, content=raw)


def assert_ok(response):
    assert response.status_code == 200, response.text
    (out,) = response.json()["outputs"]
    assert (out["name"], out["shape"], out["datatype"]) == ("Plus214_Output_0", [1, 10], "FP32")
    assert len(out["data"]) == 10 and np.isfinite(out["data"]).all()
    return out["data"]


@pytest.mark.parametrize("url, expected", [
    ("/v2/health/live", {"live": True}),
    ("/v2/health/ready", {"live": True, "ready": True}),
    ("/v2", {"name": "mnist-oip", "version": "1.0.0", "extensions": []}),
    ("/v2/", {"name": "mnist-oip", "version": "1.0.0", "extensions": []}),
    ("/v2/models", {"models": ["mnist-12"]}),
    ("/v2/models/mnist-12/ready", {"name": "mnist-12", "ready": True}),
    ("/v2/models/mnist-12/versions/1/ready", {"name": "mnist-12", "ready": True}),
])
def test_get_endpoints(client, url, expected):
    response = client.get(url)
    assert (response.status_code, response.json()) == (200, expected)


@pytest.mark.parametrize("url", ["/v2/models/mnist-12", "/v2/models/mnist-12/versions/1"])
def test_metadata(client, url):
    meta = client.get(url).json()
    assert meta["platform"] == "onnx_onnxv1"
    assert meta["inputs"] == [{"name": "Input3", "datatype": "FP32", "shape": [1, 1, 28, 28]}]
    assert meta["outputs"] == [{"name": "Plus214_Output_0", "datatype": "FP32", "shape": [1, 10]}]


def test_matches_reference_implementation(client, model_path):
    x = np.random.default_rng(1).random((1, 1, 28, 28), dtype=np.float32)
    expected = ReferenceEvaluator(model_path).run(None, {"Input3": x})[0].ravel()
    flat = assert_ok(post(client, body(x.ravel().tolist())))
    nested = assert_ok(post(client, body(x.tolist())))
    np.testing.assert_allclose(flat, expected, rtol=1e-4, atol=1e-5)
    assert flat == nested


def test_id_is_echoed_only_when_given(client):
    assert post(client, {"id": "a1", **body()}).json()["id"] == "a1"
    assert "id" not in post(client, body()).json()


def test_versioned_infer_and_output_selection(client):
    payload = {**body(), "outputs": [{"name": "Plus214_Output_0"}]}
    assert_ok(post(client, payload, "/v2/models/mnist-12/versions/1/infer"))


BAD = {
    "empty": "", "not json": "{", "bad utf8": b"\xff\xfe", "null": "null", "array": "[]",
    "deep": "[" * 100_000, "no inputs": {}, "empty inputs": {"inputs": []},
    "two inputs": {"inputs": body()["inputs"] * 2},
    "wrong name": body(name="x"), "wrong dtype": body(datatype="INT64"),
    "wrong shape": body(shape=[1, 784]), "negative shape": body(shape=[-1, 1, 28, 28]),
    "huge shape": body(shape=[10**30, 1, 28, 28]),
    "short": body([1.0] * 783), "long": body([1.0] * 785), "no data": body([]),
    "string": body(["1"] * 784), "bool": body([True] * 784), "null item": body([None] * 784),
    "ragged": body([[[[0.0] * 28] * 27 + [[0.0] * 27]]]),
    "nan": body([float("nan")] * 784), "inf": body([float("inf")] * 784),
    "above fp32": body([1e39] * 784), "above fp64": body([10**400] * 784),
    "int id": {"id": 1, **body()}, "unknown output": {**body(), "outputs": [{"name": "x"}]},
    "lone surrogate": '{"id":"\\ud800","inputs":[]}',
}


@pytest.mark.parametrize("payload", BAD.values(), ids=BAD.keys())
def test_bad_request_is_400_with_error(client, payload):
    response = post(client, payload)
    assert response.status_code == 400, response.text
    assert isinstance(response.json()["error"], str)
    assert len(response.content) < 2000


@pytest.mark.parametrize("url", [
    "/v2/models/x", "/v2/models/x/ready", "/v2/models/mnist-12/versions/9", "/nope",
])
def test_unknown_is_404(client, url):
    response = client.get(url)
    assert response.status_code == 404 and "error" in response.json()


def test_infer_unknown_model_and_method(client):
    assert post(client, body(), "/v2/models/x/infer").status_code == 404
    response = client.get(INFER)
    assert response.status_code == 405 and "error" in response.json()


def test_body_limit(client):
    assert post(client, b" " * (1024 * 1024 + 1)).status_code == 413


@settings(max_examples=100, deadline=None)
@given(st.lists(st.one_of(st.floats(-FP32_MAX, FP32_MAX), st.integers(-2**70, 2**70),
                          st.sampled_from([FP32_MAX, -FP32_MAX, 0.0, -0.0, 5e-324])),
                min_size=8, max_size=8))
def test_any_valid_input_gives_finite_output(client, values):
    assert_ok(post(client, body(values * 98)))


json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(),
    lambda c: st.lists(c) | st.dictionaries(st.text(), c), max_leaves=10)


@settings(max_examples=300, deadline=None)
@given(st.sampled_from(["name", "shape", "datatype", "data", "parameters"]), json_values)
def test_garbage_never_gives_500(client, field, value):
    assert post(client, body(**{field: value})).status_code in (200, 400)

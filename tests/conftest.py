import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model import Model
from tests.make_stub_model import make_stub_model


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("model") / "stub.onnx")
    make_stub_model(path)
    return path


@pytest.fixture(scope="session")
def client(model_path):
    app = create_app(Model(model_path, name="mnist-12", version="1"))
    return TestClient(app, raise_server_exceptions=False)

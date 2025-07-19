import pytest
from starlette.testclient import TestClient

from web_app.antivirus.clamav.connector import ClamavConnector
from web_app.database.valkey.connector import ValkeyConnector
from web_app.main import app


@pytest.fixture(scope="function")
def initialized_app(
    mocker,
    fake_valkey,
    fake_antivirus_socket_for_non_malformed_files,
    fake_script_model,
):
    mocker.patch.object(ValkeyConnector, "_create_connection", return_value=fake_valkey)
    mocker.patch.object(
        ClamavConnector,
        "_create_socket",
        return_value=fake_antivirus_socket_for_non_malformed_files,
    )
    mocker.patch(
        "web_app.model.document_classifier.torch.jit.load",
        return_value=fake_script_model,
    )
    with TestClient(app=app, raise_server_exceptions=False) as client:
        yield client


@pytest.fixture(scope="session")
def document_hash_v1():
    return "v1_9e2e157be3cd927f16faac37bf9167b85cbdd81ea83264837e4802e04713239f"


@pytest.fixture(scope="session")
def document_hash_v2():
    return "v2_9e2e157be3cd927f16faac37bf9167b85cbdd81ea83264837e4802e04713239f"


@pytest.fixture(scope="session")
def request_body(one_page_document_content):
    return {"document": ("test.pdf", one_page_document_content, "application/pdf")}


@pytest.fixture(scope="session")
def request_headers():
    return {
        "Content-Length": "4318",
        "Content-Type": "multipart/form-data; boundary=----WebKitFormBoundaryovh3ZI9xJeH2sx4q",
    }


@pytest.fixture(scope="session")
def request_endpoint_v1():
    return "/v1/predict"


@pytest.fixture(scope="session")
def request_endpoint_v2():
    return "/v2/predict"

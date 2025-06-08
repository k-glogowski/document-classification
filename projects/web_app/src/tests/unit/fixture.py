import pytest
from starlette.testclient import TestClient

from web_app.antivirus.clamav.connector import ClamavConnector
from web_app.database.valkey.connector import ValkeyConnector
from web_app.main import app


@pytest.fixture(scope="module")
def initialized_app(module_mocker):
    module_mocker.patch.object(ValkeyConnector, "_create_connection", return_value=None)
    module_mocker.patch.object(ValkeyConnector, "close", return_value=None)
    module_mocker.patch.object(ClamavConnector, "_create_socket", return_value=None)
    with TestClient(app=app, raise_server_exceptions=False) as client:
        yield client

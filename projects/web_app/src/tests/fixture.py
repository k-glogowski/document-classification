import fakeredis
import pytest


class ClamdNetworkSocketStub:
    def __init__(self, return_malformed: bool = False, *args, **kwargs):
        self.return_malformed = return_malformed

    def ping(self):
        pass

    def instream(self, buff):
        return (
            {"stream": ("FOUND", "Eicar-Test-Signature")}
            if self.return_malformed
            else {"stream": ("OK", None)}
        )


@pytest.fixture(scope="session")
def one_page_document_content():
    with open("../tests/resources/test.pdf", "rb") as file:
        file_content = file.read()

    return file_content


@pytest.fixture(scope="session")
def two_pages_document_content():
    with open("../tests/resources/test_2_pages.pdf", "rb") as file:
        file_content = file.read()

    return file_content


@pytest.fixture(scope="function")
def fake_antivirus_socket_for_non_malformed_files():
    return ClamdNetworkSocketStub()


@pytest.fixture(scope="function")
def fake_antivirus_socket_for_malformed_files():
    return ClamdNetworkSocketStub(return_malformed=True)


@pytest.fixture(scope="function")
def fake_valkey():
    return fakeredis.FakeRedis()

import os

import pytest


@pytest.fixture(scope="session", autouse=True)
def test_directory():
    print(
        f"test dir:: {os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))}"
    )
    os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "web_app")))

import torch

from web_app.database.valkey.client import ValkeyClient
from web_app.database.valkey.connector import ValkeyConnector
from tests.fixture import fake_valkey

raise Exception("ValkeyClient expects different class")

def test_read_when_key_exists(mocker, fake_valkey):
    # given
    mocker.patch.object(ValkeyConnector, "_create_connection", return_value=fake_valkey)
    connector = ValkeyConnector("0.0.0.0", 0)
    redis_client = ValkeyClient(connector)
    key = "test_key"
    value = 42
    fake_valkey.set(key, value)

    # when
    result = redis_client.read(key)

    # then
    assert result == torch.tensor([value])


def test_read_when_key_not_exists(mocker, fake_valkey):
    # given
    mocker.patch.object(ValkeyConnector, "_create_connection", return_value=fake_valkey)
    connector = ValkeyConnector("0.0.0.0", 0)
    redis_client = ValkeyClient(connector)
    key = "non_existent_key"

    # when
    result = redis_client.read(key)

    # then
    assert result is None


def test_write(mocker, fake_valkey):
    # given
    mocker.patch.object(ValkeyConnector, "_create_connection", return_value=fake_valkey)
    connector = ValkeyConnector("0.0.0.0", 0)
    redis_client = ValkeyClient(connector)
    key = "test_key"
    value = 42

    # when
    before_write = redis_client.read(key)
    redis_client.write(key, value)
    after_write = redis_client.read(key)

    # then
    assert before_write is None
    assert after_write == torch.tensor([value])

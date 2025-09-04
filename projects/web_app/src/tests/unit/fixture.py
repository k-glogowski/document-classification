from io import BytesIO

import fsspec
import pytest
import torch


@pytest.fixture(scope="session")
def model_in_in_memory_filesystem(fake_script_model):
    buffer = BytesIO()
    torch.jit.save(fake_script_model, buffer)
    buffer.seek(0)
    fs = fsspec.filesystem("memory")
    with fs.open("memory://model.pt", "wb") as f:
        f.write(buffer.read())

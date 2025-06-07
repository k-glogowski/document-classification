import logging
from copy import deepcopy

import fsspec
import torch
from fsspec import AbstractFileSystem
from kedro.io.core import get_protocol_and_path

logger = logging.getLogger("ml_pipelines")


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def freez_model(model: torch.nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def get_model_device(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def get_filesystem(
        path: str, fs_args: dict | None = None, credentials: dict | None = None
) -> AbstractFileSystem:
    _fs_args = deepcopy(fs_args) or {}
    _credentials = deepcopy(credentials) or {}

    protocol, _ = get_protocol_and_path(path)
    if protocol == "file":
        _fs_args.setdefault("auto_mkdir", True)

    return fsspec.filesystem(protocol, **{**_credentials, **_fs_args})

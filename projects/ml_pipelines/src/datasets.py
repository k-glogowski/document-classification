from typing import Any

import pandas as pd
from fsspec import AbstractFileSystem
from kedro.io import AbstractDataset

from ml_pipelines.utils import get_filesystem


class PyMuPdfDirDataset(AbstractDataset["PyMuPdfDirDataset", Any]):
    def __init__(
        self,
        filepath: str,
        fs_args: dict | None = None,
        credentials: dict | None = None,
    ):

        self.data_file_path = filepath
        self.data: pd.DataFrame | None = None
        self._fs: AbstractFileSystem = get_filesystem(
            self.data_file_path, fs_args, credentials
        )

    # Kedro Dataset methods
    def load(self) -> pd.DataFrame:
        self.data = pd.read_csv(self.data_file_path)
        return self.data

    def save(self, data: pd.DataFrame) -> None:
        self.data = data
        with self._fs.open(self.data_file_path, "wt", encodings="utf-8") as f:
            data.to_csv(f, index=False)

    def _describe(self) -> dict[str, Any]:
        return {
            "type": "PyMuPdfDirDataset",
            "data_file_path": self.data_file_path,
        }
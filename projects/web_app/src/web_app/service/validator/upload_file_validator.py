import logging

from fastapi import UploadFile
from fastapi.exceptions import RequestValidationError


class UploadFileValidator:

    def __init__(self):
        self.supported_content_types = [
            "application/pdf",
        ]
        self.max_file_size = 2 * 1024 * 1024  # 2 MB

    def validate(self, upload_file: UploadFile) -> None:
        logging.info("Upload file validation started.")
        errors: list[str] = []
        self._validate_content_type(upload_file.content_type, errors)
        self._validate_size(upload_file.size, errors)
        if len(errors) > 0:
            raise RequestValidationError(errors)
        logging.info("Upload file validation completed successfully.")

    def _validate_content_type(
        self, content_type: str | None, error_collector: list[str]
    ) -> None:
        if content_type is None:
            error_collector.append("Content type is missing")
        elif content_type not in self.supported_content_types:
            error_collector.append(f"Unsupported content type: {content_type}")

    def _validate_size(self, size: int | None, error_collector: list[str]):
        if size is None:
            error_collector.append("File size is missing")
        elif size <= 0:
            error_collector.append("File size must be greater than 0")
        elif size > self.max_file_size:
            error_collector.append(
                f"File size exceeds the maximum limit of {self.max_file_size} bytes"
            )
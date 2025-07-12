import logging

import torch
from torch.jit import ScriptModule

from web_app.utils.device import get_device


class DocumentClassifier:
    def __init__(self, model: ScriptModule):
        self.model = model
        self.model.eval()

    @classmethod
    def from_path(cls, path: str) -> "DocumentClassifier":
        logging.info("Creating DocumentClusteringModel from model state path.")
        model = torch.jit.load(path).to(get_device())
        return cls(model)

    def classify(
        self, document_as_images: torch.Tensor, lengths: torch.Tensor
    ) -> list[dict[str, int | float]]:
        with torch.no_grad():
            output = self.model.predict_proba(document_as_images, lengths)
        return output

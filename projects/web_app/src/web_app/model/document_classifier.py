import logging
from dataclasses import dataclass

import numpy as np
import torch
from torch.jit import ScriptModule
from torch.nn.functional import softmax

from web_app.utils.device import get_device


@dataclass
class ClassificationOutput:
    label: int
    confidence: float


class DocumentClassifier:
    def __init__(self, model: ScriptModule):
        self.model = model
        self.model.eval()

    @classmethod
    def from_path(cls, path: str) -> "DocumentClassifier":
        logging.info("Creating DocumentClusteringModel from model state path.")
        model = torch.jit.load(path).to(get_device())
        return cls(model)

    def classify(self, document_as_images: torch.Tensor, lengths: torch.Tensor) -> list[dict[str, int | float]]:
        with torch.no_grad():
            output = self.model(document_as_images, lengths).squeeze(0)

        predicted_proba = softmax(output, dim=0).cpu().numpy()
        labels_sorted_by_proba = np.argsort(-predicted_proba)
        classification_result = [
            {
                "label": int(label),
                "confidence": float(predicted_proba[label])
            } for label in labels_sorted_by_proba
        ]

        return classification_result

"""
This is a boilerplate pipeline 'nn_model_training'
generated using Kedro 0.19.13
"""
from typing import Any

import timm

from ml_pipelines.models import AvgImageEncoder, RecursiveImageEncoder, DocumentClassifier, MLP


def build_model(config: dict[str, Any]) -> DocumentClassifier:
    encoder = _build_encoder(config["encoder"])
    classification_head = MLP(input_size=encoder.output_size, **config["classification_head"])
    return DocumentClassifier(encoder=encoder, classification_head=classification_head)

def _build_encoder(config: dict[str, Any]) -> AvgImageEncoder | RecursiveImageEncoder:
    backbone = timm.create_model(config["backbone"], pretrained=True, num_classes=0)
    encoder: AvgImageEncoder | RecursiveImageEncoder
    if config["type"].lower() == "avg":
        encoder = AvgImageEncoder(backbone)
    else:
        encoder = RecursiveImageEncoder(backbone, **config["rnn"])
    return encoder

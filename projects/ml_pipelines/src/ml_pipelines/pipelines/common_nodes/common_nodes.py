from typing import Any, Callable

import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from common.image_transformers import transform
from common.torch_utils import get_model_device, freez_model
from ml_pipelines.classification_report import ClassificationReport
from ml_pipelines.models import DocumentClassifier


def build_image_transformer(
        config: dict[str, Any], seed: int
) -> Callable[[Image.Image], torch.Tensor]:
    return transform(config, seed)


def build_criterion() -> nn.Module:
    return nn.CrossEntropyLoss()


def train_one_epoch(
        model: DocumentClassifier,
        train_dataloader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
        classification_report: ClassificationReport,
):
    model.train()
    model_device = get_model_device(model)
    epoch_loss = 0
    y_true = torch.empty(0).to(model_device)
    y_pred = torch.empty(0).to(model_device)
    optimizer.zero_grad()

    for items, lengths, labels in tqdm(train_dataloader):
        items, lengths, labels = (
            items.to(model_device),
            lengths.to(model_device),
            labels.to(model_device),
        )
        output = model(items, lengths)
        _, labels_pred = output.max(dim=1)

        y_true = torch.cat((y_true, labels), dim=0)
        y_pred = torch.cat((y_pred, labels_pred), dim=0)

        loss = criterion(output, labels)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * items.size(0)
    avg_epoch_loss = epoch_loss / len(train_dataloader.dataset)
    accuracy, precision, recall, f1 = classification_report.generate(y_pred, y_true)
    return avg_epoch_loss, accuracy, precision, recall, f1


def evaluate(
        model: DocumentClassifier,
        dataloader: DataLoader,
        criterion: nn.Module,
        classification_report: ClassificationReport,
):
    model.eval()
    freez_model(model.encoder.backbone)
    model_device = get_model_device(model)
    with torch.no_grad():
        epoch_loss = 0
        y_true = torch.empty(0).to(model_device)
        y_pred = torch.empty(0).to(model_device)

        for items, lengths, labels in tqdm(dataloader):
            items, lengths, labels = (
                items.to(model_device),
                lengths.to(model_device),
                labels.to(model_device),
            )
            output = model(items, lengths)
            _, labels_pred = output.max(dim=1)

            y_true = torch.cat((y_true, labels), dim=0)
            y_pred = torch.cat((y_pred, labels_pred), dim=0)

            loss = criterion(output, labels)
            epoch_loss += loss.item() * items.size(0)
    avg_epoch_loss = epoch_loss / len(dataloader.dataset)
    accuracy, precision, recall, f1 = classification_report.generate(y_pred, y_true)
    return avg_epoch_loss, accuracy, precision, recall, f1

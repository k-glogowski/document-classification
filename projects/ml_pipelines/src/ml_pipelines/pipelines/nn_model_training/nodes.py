"""
This is a boilerplate pipeline 'nn_model_training'
generated using Kedro 0.19.13
"""
from typing import Any, Callable

import mlflow
import timm
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets import ImageSequencesDataset
from ml_pipelines.classification_report import ClassificationReport
from ml_pipelines.early_stopper import EarlyStopper, StopMetric
from ml_pipelines.image_transformers import transform
from ml_pipelines.models import AvgImageEncoder, RecursiveImageEncoder, DocumentClassifier, MLP
from ml_pipelines.utils import get_device, logger, freez_model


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


def build_image_transformer(config: dict[str, Any], seed: int) -> Callable[[Image.Image], torch.Tensor]:
    mlflow.log_params(config)
    return transform(config, seed)


def build_dataloader(
        dataset: ImageSequencesDataset,
        image_transformer: Callable[[Image.Image], torch.Tensor],
        batch_size: int,
        collate_fn: Callable[[list], Any],
        shuffle: bool = False,
) -> DataLoader:
    dataloader = DataLoader(
        dataset.with_transform(image_transformer),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )
    return dataloader


def build_criterion() -> nn.Module:
    return nn.CrossEntropyLoss()


def evaluate(model: DocumentClassifier, dataloader: DataLoader, criterion: nn.Module):
    model.eval()
    freez_model(model.encoder.backbone)
    classification_report = ClassificationReport(model.get_device())
    with torch.no_grad():
        epoch_loss = 0
        y_true = torch.empty(0).to(model.get_device())
        y_pred = torch.empty(0).to(model.get_device())

        for items, lengths, labels in tqdm(dataloader):
            items, lengths, labels = items.to(model.get_device()), lengths.to(model.get_device()), labels.to(
                model.get_device())
            output = model((items, lengths))
            _, labels_pred = output.max(dim=1)

            y_true = torch.cat((y_true, labels), dim=0)
            y_pred = torch.cat((y_pred, labels_pred), dim=0)

            loss = criterion(output, labels)
            epoch_loss += loss.item() * items.size(0)
    avg_epoch_loss = epoch_loss / len(dataloader.dataset)
    accuracy, precision, recall, f1 = classification_report.generate(y_pred, y_true)
    return avg_epoch_loss, accuracy, precision, recall, f1


def train(model: DocumentClassifier,
          train_dataloader: DataLoader,
          valid_dataloader: DataLoader,
          criterion: nn.Module,
          config: dict[str, Any]) -> DocumentClassifier:
    early_stopper = EarlyStopper(**config["early_stopper"])
    stop_metric = StopMetric[config["stop_metric"]]
    freez_model(model.encoder.backbone)
    model.to(get_device())
    optimizer = optim.Adam(model.parameters(), **config["optimizer"])
    for epoch in tqdm(range(config["epochs"])):
        metrics_train = _train_one_epoch(model, train_dataloader, optimizer, criterion)
        metrics_valid = evaluate(model, valid_dataloader, criterion)
        logger.info(f"Epoch {epoch + 1}:")
        logger.info(
            f"loss_train={metrics_train[0]}, accuracy_train={metrics_train[1]}, precision_train={metrics_train[2]}, recall_train={metrics_train[3]}, f1_train={metrics_train[4]}")
        logger.info(
            f"loss_valid={metrics_valid[0]}, accuracy_valid={metrics_valid[1]}, precision_valid={metrics_valid[2]}, recall_valid={metrics_valid[3]}, f1_valid={metrics_valid[4]}")
        if early_stopper.early_stop(metrics_valid[stop_metric.value], model):
            logger.info(f"Early stopping on epoch {epoch + 1}, {stop_metric.name}: {metrics_valid[stop_metric.value]}")
            break
    if early_stopper.best_model_state_dict is not None:
        model.load_state_dict(early_stopper.best_model_state_dict)

    return model


def _train_one_epoch(model: DocumentClassifier, train_dataloader: DataLoader, optimizer: optim.Optimizer, criterion: nn.Module):
    classification_report = ClassificationReport(model.get_device())
    model.train()
    epoch_loss = 0
    y_true = torch.empty(0).to(model.get_device())
    y_pred = torch.empty(0).to(model.get_device())
    optimizer.zero_grad()

    for items, lengths, labels in tqdm(train_dataloader):
        items, lengths, labels = items.to(model.get_device()), lengths.to(model.get_device()), labels.to(
            model.get_device())
        output = model((items, lengths))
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

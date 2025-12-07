"""
This is a boilerplate pipeline 'hyperparams_optimization'
generated using Kedro 0.19.13
"""
from typing import Callable

import mlflow
import optuna
import timm
import torch
from PIL import Image
from optuna.study import StudyDirection
from torch import nn
from torch.utils.data import DataLoader

from common.collators import collate_fn
from common.torch_utils import get_device, freez_model, get_model_device
from datasets import ImageSequencesDataset
from ml_pipelines.classification_report import ClassificationReport
from ml_pipelines.metrics import Metric
from ml_pipelines.models import AvgImageEncoder, RecursiveImageEncoder, MLP, DocumentClassifier
from ml_pipelines.pipelines.common_nodes.common_nodes import train_one_epoch, evaluate


def optimize_hyperparameters(
        train_dataset: ImageSequencesDataset,
        evaluate_dataset: ImageSequencesDataset,
        train_transformer: Callable[[Image.Image], torch.Tensor],
        evaluate_transformer: Callable[[Image.Image], torch.Tensor],
        criterion: nn.Module,
        encoder_backbone: str,
        config: dict,
        output_size: int,
) -> dict:
    def objective(trial: optuna.Trial) -> float:
        encoder = _build_encoder(trial, encoder_backbone, config["space"])
        classification_head = _build_classification_head(trial, encoder.output_size, output_size, config["space"]["classification_head"])
        model = DocumentClassifier(encoder=encoder, classification_head=classification_head)
        model.to(get_device())
        freez_model(model.encoder.backbone)

        optimizer = _build_optimizer(trial, model, config["space"]["optimizer"])
        train_loader = _build_dataloader(trial, train_transformer, True, train_dataset, config["space"]["data_loader"])
        eval_loader = _build_dataloader(trial, evaluate_transformer, False, evaluate_dataset,
                                        config["space"]["data_loader"])
        classification_report = ClassificationReport(get_model_device(model))
        metric = Metric[config["metric"]]

        for epoch in range(config.get("epochs", 3)):
            train_one_epoch(
                model, train_loader, optimizer, criterion, classification_report
            )
            metrics_valid = evaluate(model, eval_loader, criterion, classification_report)

            trial.report(metrics_valid[metric.value], step=epoch)

            if trial.should_prune():
                raise optuna.TrialPruned()


        return metrics_valid[metric.value]

    metric = Metric[config["metric"]]
    study = optuna.create_study(direction=_calculate_optimization_direction(metric), sampler=optuna.samplers.TPESampler())
    study.optimize(objective, n_trials=config["n_iter"], n_jobs=-1, show_progress_bar=True)

    for trial in study.trials:
        with mlflow.start_run(nested=True):
            mlflow.log_params(trial.params)
            mlflow.log_metric(config["metric"], trial.value)

    best_params = study.best_trial.params

    return {"optimized_hyperparams": best_params}

def _build_dataloader(trial: optuna.Trial, image_transformer: Callable[[Image.Image], torch.Tensor], shuffle: bool, dataset: ImageSequencesDataset, config: dict) -> DataLoader:
    batch_size = trial.suggest_int("batch_size", config["batch_size"]["low"], config["batch_size"]["high"])

    dataloader = DataLoader(
        dataset.with_transform(image_transformer),
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )

    return dataloader

def _build_encoder(trial: optuna.Trial, encoder_backbone: str, config: dict) -> AvgImageEncoder | RecursiveImageEncoder:
    backbone = timm.create_model(encoder_backbone, pretrained=True, num_classes=0)
    encoder_type = trial.suggest_categorical("encoder_type", config["encoder_type"]["choices"])

    if encoder_type == "avg":
        encoder = AvgImageEncoder(backbone=backbone)
    elif encoder_type == "rnn":
        encoder_hyperparameters = _build_hyperparams(trial, config["encoder_rnn"])

        encoder = RecursiveImageEncoder(
            backbone=backbone,
            **encoder_hyperparameters
        )
    else:
        raise ValueError(f"Unknown encoder type: {config['type']}")
    return encoder


def _build_classification_head(trial: optuna.Trial, input_size: int, output_size: int, config: dict) -> MLP:
    classification_head_hyperparameters = _build_hyperparams(trial, config)
    classification_head = MLP(
        input_size=input_size,
        output_size=output_size,
        **classification_head_hyperparameters
    )
    return classification_head



def _build_hyperparams(trial: optuna.Trial, config: list) -> dict:
    hyperparameters = {}
    for param in config:
        if param["type"].lower() == "float":
            hyperparameters[param["name"]] = trial.suggest_float(param["name"], param["low"], param["high"])
        elif param["type"].lower() == "integer":
            hyperparameters[param["name"]] = trial.suggest_int(param["name"], param["low"], param["high"])
        elif param["type"].lower() == "categorical":
            hyperparameters[param["name"]] = trial.suggest_categorical(param["name"], param["choices"])
        else:
            raise ValueError("Unknown parameter type")

    return hyperparameters


def _build_optimizer(trial: optuna.Trial, model: nn.Module, config: dict) -> torch.optim.Optimizer:
    lr = trial.suggest_categorical("lr", config["lr"]["choices"])
    return torch.optim.Adam(model.parameters(), lr=lr)

def _calculate_optimization_direction(metric: Metric) -> StudyDirection:
    if metric in {
        Metric.ACCURACY,
        Metric.PRECISION,
        Metric.RECALL,
        Metric.F1,
    }:
        return StudyDirection.MAXIMIZE
    elif metric in {
        Metric.LOSS
    }:
        return StudyDirection.MINIMIZE
    else:
        raise ValueError(f"Unknown metric: {metric}")

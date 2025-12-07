"""
This is a boilerplate pipeline 'hyperparams_optimization'
generated using Kedro 0.19.13
"""

from kedro.pipeline import node, Pipeline, pipeline  # noqa

from ml_pipelines.pipelines.common_nodes.common_nodes import build_image_transformer, build_criterion
from ml_pipelines.pipelines.hyperparams_optimization.nodes import optimize_hyperparameters


def create_hyperparams_optimization_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(
            name="build_train_image_to_tensor_transformer_node",
            inputs=["params:train.transformer", "params:seed"],
            outputs="train_image_to_tensor_transformer",
            func=build_image_transformer,
        ),
        node(
            name="build_evaluate_image_to_tensor_transformer_node",
            inputs=["params:eval.transformer", "params:seed"],
            outputs="evaluate_image_to_tensor_transformer",
            func=build_image_transformer,
        ),
        node(
            name="build_criterion_node",
            inputs=None,
            outputs="criterion",
            func=build_criterion,
        ),
        node(
            name="optimize_hyperparameters_node",
            inputs=[
                "nn_data_train",
                "nn_data_val",
                "train_image_to_tensor_transformer",
                "evaluate_image_to_tensor_transformer",
                "criterion",
                "params:model.encoder.backbone",
                "params:optimize",
                "params:model.classification_head.output_size",
            ],
            outputs="best_hyperparameters",
            func=optimize_hyperparameters,
        )
    ])

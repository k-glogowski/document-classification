"""
This is a boilerplate pipeline 'nn_model_training'
generated using Kedro 0.19.13
"""

from kedro.pipeline import node, Pipeline, pipeline  # noqa

from ml_pipelines.pipelines.nn_model_training.nodes import build_model


def create_nn_model_training_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(
            name="build_model_node",
            inputs=["params:model"],
            outputs="model",
            func=build_model,
        ),
    ])

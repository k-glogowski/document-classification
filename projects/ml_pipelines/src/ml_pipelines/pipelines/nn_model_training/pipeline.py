"""
This is a boilerplate pipeline 'nn_model_training'
generated using Kedro 0.19.13
"""

from kedro.pipeline import node, Pipeline, pipeline  # noqa


def create_nn_model_training_pipeline(**kwargs) -> Pipeline:
    return pipeline([
        node(
            name="test",
            func=lambda: "This is a placeholder for the neural network model training pipeline.",
            inputs=None,
            outputs="out"
        )
    ])

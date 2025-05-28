"""Project pipelines."""

from kedro.pipeline import Pipeline, node

from ml_pipelines.pipelines.classification import create_pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    pipelines: dict[str, Pipeline] = {}
    # https://github.com/kedro-org/kedro/issues/2526
    pipelines["__default__"] = create_pipeline()
    return pipelines

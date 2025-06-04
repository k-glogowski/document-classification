"""Project pipelines."""

from kedro.pipeline import Pipeline

from ml_pipelines.pipelines.data_preprocessing.pipeline import create_data_preprocessing_pipeline


def register_pipelines() -> dict[str, Pipeline]:
    """Register the project's pipelines.

    Returns:
        A mapping from pipeline names to ``Pipeline`` objects.
    """
    pipelines: dict[str, Pipeline] = {}
    # https://github.com/kedro-org/kedro/issues/2526
    pipelines["__default__"] = create_data_preprocessing_pipeline()
    pipelines["data_preprocessing"] = create_data_preprocessing_pipeline()
    return pipelines

"""Read and persist local scikit-learn model artifacts."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted


def save_pipeline(pipeline: Pipeline, path: Path) -> None:
    """Publish the model file atomically after training and scoring."""
    if path.suffix.lower() != ".joblib":
        raise ValueError("The model output must have a .joblib extension")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".joblib", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(pipeline, temporary, compress=3)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_pipeline(path: Path) -> Pipeline:
    """Load a trusted local artifact and verify it is a fitted pipeline."""
    model = joblib.load(path)
    if not isinstance(model, Pipeline):
        raise ValueError("The model artifact must contain a fitted scikit-learn pipeline")
    check_is_fitted(model)
    return model

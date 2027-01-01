"""Model serialization and loading helpers using joblib."""

from pathlib import Path
import joblib
import numpy as np
from sklearn.pipeline import Pipeline

try:
    from src.evaluate import evaluate_model
    from src.market_config import format_inr
    from src.model import train_pipeline
except ImportError:
    from evaluate import evaluate_model
    from market_config import format_inr
    from model import train_pipeline


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parent.parent / "models" / "house_price_pipeline.joblib"
)


def save_pipeline(
    pipeline: Pipeline,
    model_path: Path = DEFAULT_MODEL_PATH,
) -> Path:
    """Save a trained Scikit-learn Pipeline to disk with joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return model_path


def load_pipeline(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a previously saved Scikit-learn Pipeline from disk."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run training/persistence first."
        )
    return joblib.load(model_path)


def main() -> None:
    """Train, save, reload, and verify the serialized house price prediction pipeline."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    pipeline, _, X_test, _, y_test = train_pipeline(data_path)

    saved_path = save_pipeline(pipeline)
    reloaded_pipeline = load_pipeline(saved_path)

    preds_in_memory = pipeline.predict(X_test)
    preds_from_disk = reloaded_pipeline.predict(X_test)
    if not np.allclose(preds_in_memory, preds_from_disk):
        raise RuntimeError("Reloaded pipeline predictions do not match in-memory pipeline.")

    metrics = evaluate_model(reloaded_pipeline, X_test, y_test)
    size_kb = saved_path.stat().st_size / 1024

    print(f"Saved trained pipeline to: {saved_path} ({size_kb:.2f} KB)")
    print("Reload verification: PASSED (predictions match in-memory pipeline)")
    print(
        f"Reloaded model test R2: {metrics['r2']:.4f}, "
        f"MAE: {format_inr(metrics['mae'], ascii_safe=True)}"
    )


if __name__ == "__main__":
    main()

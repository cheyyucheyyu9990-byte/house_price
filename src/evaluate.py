"""Model evaluation and coefficient interpretation for house price prediction."""

from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline

try:
    from src.market_config import format_inr
    from src.model import train_pipeline
except ImportError:
    from market_config import format_inr
    from model import train_pipeline


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Compute MAE, RMSE, and R2 score on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    return {
        "mae": float(mean_absolute_error(y_test, y_pred)),
        "rmse": float(root_mean_squared_error(y_test, y_pred)),
        "r2": float(r2_score(y_test, y_pred)),
    }


def extract_coefficients(pipeline: Pipeline) -> pd.DataFrame:
    """Return a DataFrame mapping each transformed feature to its learned coefficient."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()

    return pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": regressor.coef_,
        }
    ).sort_values(by="coefficient", ascending=False, ignore_index=True)


def main() -> None:
    """Train the model pipeline and evaluate metrics and coefficients on the test set."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    pipeline, _, X_test, _, y_test = train_pipeline(data_path)

    metrics = evaluate_model(pipeline, X_test, y_test)
    intercept = float(pipeline.named_steps["regressor"].intercept_)
    coef_df = extract_coefficients(pipeline)

    print("=== Test Set Evaluation Metrics (INR) ===")
    print(f"MAE:  {format_inr(metrics['mae'], ascii_safe=True)}")
    print(f"RMSE: {format_inr(metrics['rmse'], ascii_safe=True)}")
    print(f"R2:   {metrics['r2']:.4f}")

    print("\n=== Model Interpretation ===")
    print(f"Intercept: {format_inr(intercept, ascii_safe=True)}")
    print(
        coef_df.to_string(
            index=False,
            float_format=lambda v: format_inr(v, ascii_safe=True),
        )
    )

    y_pred = pipeline.predict(X_test)
    comparison = X_test.copy()
    comparison["actual_price"] = y_test.values
    comparison["predicted_price"] = y_pred.round(2)
    comparison["error"] = (comparison["actual_price"] - comparison["predicted_price"]).round(2)

    print("\n=== Sample Test Predictions (First 5) ===")
    print(comparison.head(5).to_string(index=False))


if __name__ == "__main__":
    main()

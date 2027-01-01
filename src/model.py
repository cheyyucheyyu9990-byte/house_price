"""Model building and training for the Home Sale Price Prediction System."""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

try:
    from src.market_config import format_inr
    from src.preprocessing import build_preprocessor, load_features_and_target
    from src.split_data import split_train_test
except ImportError:
    from market_config import format_inr
    from preprocessing import build_preprocessor, load_features_and_target
    from split_data import split_train_test


def build_model_pipeline() -> Pipeline:
    """Create a Scikit-learn Pipeline combining preprocessing and LinearRegression."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", LinearRegression()),
        ]
    )


def train_pipeline(
    data_path: Path,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[Pipeline, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load data, split train/test, and fit the LinearRegression pipeline on training data."""
    X, y = load_features_and_target(data_path)
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_model_pipeline()
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, X_test, y_train, y_test


def main() -> None:
    """Train the LinearRegression pipeline and confirm fit completion."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    pipeline, X_train, X_test, y_train, _ = train_pipeline(data_path)

    regressor: LinearRegression = pipeline.named_steps["regressor"]
    feature_names = list(pipeline.named_steps["preprocessor"].get_feature_names_out())

    print("Model training complete.")
    print(f"Fitted on X_train={X_train.shape}, held out X_test={X_test.shape}")
    print(f"Intercept: {format_inr(regressor.intercept_, ascii_safe=True)}")
    print(f"Learned {len(regressor.coef_)} coefficients for features: {feature_names}")

    sample_pred = pipeline.predict(X_train.iloc[[0]])[0]
    print(
        f"Training sanity check -> Actual: {format_inr(y_train.iloc[0], ascii_safe=True)}, "
        f"Predicted: {format_inr(sample_pred, ascii_safe=True)}"
    )


if __name__ == "__main__":
    main()

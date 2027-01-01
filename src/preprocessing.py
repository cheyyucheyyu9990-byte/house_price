"""Data loading and preprocessing pipeline for house price prediction."""

from pathlib import Path
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder


NUMERIC_FEATURES = ["area", "bedrooms", "bathrooms"]
CATEGORICAL_FEATURES = ["location_category", "state", "pin_tier"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "price"


def load_features_and_target(data_path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load dataset from CSV and split into feature matrix X and target vector y."""
    df = pd.read_csv(data_path, dtype={"pincode": str})
    required_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    clean_df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN]).copy()
    X = clean_df[FEATURE_COLUMNS]
    y = clean_df[TARGET_COLUMN]
    return X, y


def build_preprocessor() -> ColumnTransformer:
    """Create a ColumnTransformer for numeric passthrough and one-hot location encoding."""
    return ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def main() -> None:
    """Verify feature separation and preprocessing transformation on data/houses.csv."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    X, y = load_features_and_target(data_path)
    preprocessor = build_preprocessor()
    X_transformed = preprocessor.fit_transform(X)

    print(f"X shape: {X.shape}, y shape: {y.shape}")
    print(f"Transformed X shape: {X_transformed.shape}")
    print("Output feature names:", list(preprocessor.get_feature_names_out()))


if __name__ == "__main__":
    main()

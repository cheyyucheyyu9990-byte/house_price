"""Train-test split utilities for the house price prediction dataset."""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from src.preprocessing import load_features_and_target
except ImportError:
    from preprocessing import load_features_and_target


def split_train_test(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify_column: str | None = "state",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and target into training and testing sets."""
    stratify = X[stratify_column] if stratify_column and stratify_column in X.columns else None
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )


def main() -> None:
    """Load dataset, perform an 80/20 train-test split, and print split diagnostics."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    X, y = load_features_and_target(data_path)
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    print(f"Total samples: {len(X)}")
    print(f"Train set: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Test set:  X_test={X_test.shape}, y_test={y_test.shape}")
    print(f"Train states: {X_train['state'].nunique()}, Test states: {X_test['state'].nunique()}")
    print("\nTrain location distribution:")
    print(X_train["location_category"].value_counts().to_dict())
    print("Test location distribution:")
    print(X_test["location_category"].value_counts().to_dict())


if __name__ == "__main__":
    main()

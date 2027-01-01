"""Exploratory Data Analysis (EDA) for the house sales dataset."""

from pathlib import Path
import pandas as pd


def run_eda(data_path: Path) -> None:
    """Load the dataset and print summary statistics, distributions, and correlations."""
    df = pd.read_csv(data_path, dtype={"pincode": str})

    print("=== Dataset Overview ===")
    print(f"Shape: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print("\nData Types:")
    print(df.dtypes)

    print("\n=== Missing Values ===")
    print(df.isna().sum())

    print("\n=== Numerical Summary Statistics ===")
    print(df.describe().round(2))

    print("\n=== Location Category Distribution & Average Price (INR) ===")
    location_summary = (
        df.groupby("location_category")["price"]
        .agg(count="count", mean_price="mean", min_price="min", max_price="max")
        .round(2)
    )
    print(location_summary)

    if "state" in df.columns:
        print("\n=== State Distribution & Average Price (INR) ===")
        state_summary = (
            df.groupby("state")["price"]
            .agg(count="count", mean_price="mean", min_price="min", max_price="max")
            .sort_values(by="mean_price", ascending=False)
            .round(2)
        )
        print(state_summary)

    if "pin_tier" in df.columns:
        print("\n=== PIN Locality Tier Distribution & Average Price (INR) ===")
        pin_tier_summary = (
            df.groupby("pin_tier")["price"]
            .agg(count="count", mean_price="mean", min_price="min", max_price="max")
            .sort_values(by="mean_price", ascending=False)
            .round(2)
        )
        print(pin_tier_summary)

    print("\n=== Correlation Matrix (Numerical Features) ===")
    print(df.corr(numeric_only=True).round(4))


def main() -> None:
    """Run EDA on data/houses.csv."""
    data_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    run_eda(data_path)


if __name__ == "__main__":
    main()

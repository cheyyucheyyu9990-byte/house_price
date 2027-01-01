"""Generate a synthetic Indian house sales dataset (INR) across every Indian PIN code."""

from pathlib import Path
import numpy as np
import pandas as pd

try:
    from src.market_config import STATE_PROFILES, compute_baseline_price_inr
    from src.pincode_resolver import (
        INDIA_PINCODES_CSV_PATH,
        STATE_SAMPLE_PINCODES,
        resolve_pincode,
    )
except ImportError:
    from market_config import STATE_PROFILES, compute_baseline_price_inr
    from pincode_resolver import (
        INDIA_PINCODES_CSV_PATH,
        STATE_SAMPLE_PINCODES,
        resolve_pincode,
    )


def _pick_location_for_pin_tier(pin_tier: str, rng: np.random.Generator) -> str:
    if pin_tier == "Prime Metro Core":
        return str(rng.choice(["Urban", "Semi-Urban"], p=[0.85, 0.15]))
    if pin_tier == "Metro Urban":
        return str(rng.choice(["Urban", "Semi-Urban"], p=[0.65, 0.35]))
    if pin_tier == "Tier-2 City Hub":
        return str(rng.choice(["Urban", "Semi-Urban", "Rural"], p=[0.50, 0.40, 0.10]))
    if pin_tier == "District Town":
        return str(rng.choice(["Urban", "Semi-Urban", "Rural"], p=[0.20, 0.55, 0.25]))
    return str(rng.choice(["Semi-Urban", "Rural"], p=[0.25, 0.75]))


def generate_house_dataset(
    pincodes_csv: Path = INDIA_PINCODES_CSV_PATH,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic dataset covering every Indian PIN code in data/india_pincodes.csv."""
    rng = np.random.default_rng(seed)

    if pincodes_csv.exists():
        pin_df = pd.read_csv(
            pincodes_csv,
            dtype={"pincode": str, "state": str, "pin_tier": str},
        )
        pin_entries = list(
            zip(pin_df["pincode"], pin_df["state"], pin_df["pin_tier"])
        )
    else:
        pin_entries = []
        for profile in STATE_PROFILES:
            sample_pins = STATE_SAMPLE_PINCODES[profile.name]
            for idx in range(30):
                pin_info = resolve_pincode(sample_pins[idx % len(sample_pins)])
                pin_entries.append((pin_info.pincode, pin_info.state, pin_info.pin_tier))

    rows = []
    for pincode, state, pin_tier in pin_entries:
        loc = _pick_location_for_pin_tier(pin_tier, rng)
        bedrooms = int(rng.integers(1, 6))
        bathrooms = int(np.clip(bedrooms - rng.choice([0, 1], p=[0.6, 0.4]), 1, 5))

        base_area = 500 + bedrooms * 380 + bathrooms * 140
        area = int(np.clip(base_area + rng.normal(0, 220), 550, 4500))

        price_raw = compute_baseline_price_inr(
            area=area,
            bedrooms=bedrooms,
            bathrooms=bathrooms,
            location_category=loc,
            state=state,
            pin_tier=pin_tier,
        ) + float(rng.normal(0, 2_20_000))
        price = int(round(max(price_raw, 12_00_000), -3))

        rows.append(
            {
                "area": area,
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "location_category": loc,
                "state": state,
                "pincode": pincode,
                "pin_tier": pin_tier,
                "price": price,
            }
        )

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


def main() -> None:
    """Generate and save the all-India PIN-code house dataset to data/houses.csv."""
    output_path = Path(__file__).resolve().parent.parent / "data" / "houses.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_house_dataset()
    df.to_csv(output_path, index=False)
    print(
        f"Saved {len(df)} rows across {df['state'].nunique()} states/UTs "
        f"and {df['pincode'].nunique()} Indian PIN codes to {output_path}"
    )


if __name__ == "__main__":
    main()

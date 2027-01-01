"""Build the master All-India PIN code tier & pricing dataset from GeoNames IN.txt."""

from pathlib import Path
import pandas as pd

try:
    from src.market_config import (
        LOCATION_PRICE_PER_SQFT_INR,
        PIN_TIER_SQFT_ADJ_INR,
        STATE_PROFILE_BY_NAME,
        compute_baseline_price_inr,
        normalize_state_name,
    )
    from src.pincode_resolver import (
        EXACT_PIN_LOCALITIES,
        POSTAL_ZONES,
        PRIME_PREFIX_RANGES,
        SORTING_DISTRICT_INFO,
    )
except ImportError:
    from market_config import (
        LOCATION_PRICE_PER_SQFT_INR,
        PIN_TIER_SQFT_ADJ_INR,
        STATE_PROFILE_BY_NAME,
        compute_baseline_price_inr,
        normalize_state_name,
    )
    from pincode_resolver import (
        EXACT_PIN_LOCALITIES,
        POSTAL_ZONES,
        PRIME_PREFIX_RANGES,
        SORTING_DISTRICT_INFO,
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_GEONAMES_PATH = PROJECT_ROOT / "data" / "geonames_raw" / "IN.txt"
INDIA_PINCODES_CSV_PATH = PROJECT_ROOT / "data" / "india_pincodes.csv"

GEONAMES_STATE_OVERRIDES = {
    "Delhi": "Delhi (NCR)",
    "Pondicherry": "Puducherry",
    "Dadra and Nagar Haveli and Daman and Diu": "Dadra & Nagar Haveli and Daman & Diu",
}


def _normalize_geonames_state(pincode: str, raw_state: str) -> str:
    if pincode.startswith("194"):
        return "Ladakh"
    mapped = GEONAMES_STATE_OVERRIDES.get(raw_state.strip(), raw_state.strip())
    return normalize_state_name(mapped)


def _suggest_location_from_pin_details(
    pincode: str,
    pin_tier: str,
    office_count: int,
) -> str:
    """Infer Urban, Semi-Urban, or Rural automatically from PIN tier and density."""
    if pin_tier in ("Prime Metro Core", "Metro Urban"):
        return "Urban"
    if pin_tier == "Tier-2 City Hub":
        suffix_num = int(pincode[3:])
        if pincode in EXACT_PIN_LOCALITIES or (suffix_num <= 60 and office_count <= 6):
            return "Urban"
        return "Semi-Urban"
    if pin_tier == "District Town":
        return "Semi-Urban"
    return "Rural"


def _classify_pin_tier(
    pincode: str,
    district: str,
    localities: str,
    office_count: int,
) -> tuple[str, str]:
    """Determine (pin_tier, suggested_location) for a real Indian PIN code."""
    if pincode in EXACT_PIN_LOCALITIES:
        _, tier = EXACT_PIN_LOCALITIES[pincode]
        return tier, _suggest_location_from_pin_details(pincode, tier, office_count)

    pin_int = int(pincode)
    for start_pin, end_pin, _ in PRIME_PREFIX_RANGES:
        if start_pin <= pin_int <= end_pin:
            return "Prime Metro Core", "Urban"

    p3 = pincode[:3]
    suffix_num = int(pincode[3:])
    district_lower = district.lower()

    if p3 in SORTING_DISTRICT_INFO:
        _, base_tier = SORTING_DISTRICT_INFO[p3]
        if "rural" in district_lower or office_count >= 14:
            tier = "District Town"
        elif base_tier == "Metro Urban":
            tier = "Tier-2 City Hub" if (suffix_num > 200 or office_count >= 10) else "Metro Urban"
        elif base_tier == "Tier-2 City Hub":
            tier = "District Town" if (suffix_num > 180 or office_count >= 8) else "Tier-2 City Hub"
        else:
            tier = base_tier
        return tier, _suggest_location_from_pin_details(pincode, tier, office_count)

    loc_lower = localities.lower()
    is_hq_or_town = (
        suffix_num <= 20
        or "g.p.o" in loc_lower
        or "h.o" in loc_lower
        or "city" in loc_lower
        or "cantt" in loc_lower
    )
    if is_hq_or_town:
        return "District Town", "Semi-Urban"

    return "Regional / Rural PIN", "Rural"


def _pick_representative_localities(places: pd.Series) -> str:
    seen: list[str] = []
    # Prefer GPO/HO/City/Town entries first when available
    cleaned = [str(p).strip() for p in places if pd.notna(p) and str(p).strip()]
    prioritized = sorted(
        set(cleaned),
        key=lambda name: (
            0
            if any(tag in name.lower() for tag in ("g.p.o", "h.o", "city", "sector", "bazar", "road"))
            else 1,
            len(name),
            name,
        ),
    )
    for name in prioritized:
        if name not in seen:
            seen.append(name)
        if len(seen) >= 3:
            break
    return ", ".join(seen)


def build_all_india_pincode_dataset(
    raw_path: Path = RAW_GEONAMES_PATH,
    output_path: Path = INDIA_PINCODES_CSV_PATH,
) -> pd.DataFrame:
    """Parse GeoNames IN.txt and write a deduplicated all-India PIN code tier dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(
            f"Raw GeoNames PIN file not found at {raw_path}."
        )

    raw_df = pd.read_csv(
        raw_path,
        sep="\t",
        header=None,
        names=[
            "country",
            "pincode",
            "place_name",
            "admin1",
            "admin1_code",
            "admin2",
            "admin2_code",
            "admin3",
            "admin3_code",
            "latitude",
            "longitude",
            "accuracy",
        ],
        dtype={
            "country": str,
            "pincode": str,
            "place_name": str,
            "admin1": str,
            "admin2": str,
            "admin3": str,
        },
        low_memory=False,
    )
    raw_df = raw_df[raw_df["pincode"].str.match(r"^[1-8]\d{5}$", na=False)].copy()
    raw_df["latitude"] = pd.to_numeric(raw_df["latitude"], errors="coerce")
    raw_df["longitude"] = pd.to_numeric(raw_df["longitude"], errors="coerce")

    records = []
    for pincode, group in raw_df.groupby("pincode", sort=True):
        pin_str = str(pincode)
        state_mode = str(group["admin1"].dropna().mode().iloc[0])
        state = _normalize_geonames_state(pin_str, state_mode)

        district_series = group["admin2"].dropna()
        district = str(district_series.mode().iloc[0]).strip() if not district_series.empty else state

        sub_series = group["admin3"].dropna()
        subdistrict = str(sub_series.mode().iloc[0]).strip() if not sub_series.empty else ""

        localities = _pick_representative_localities(group["place_name"])
        office_count = int(len(group))
        pin_tier, suggested_location = _classify_pin_tier(
            pin_str, district, localities, office_count
        )

        lat_val = group["latitude"].dropna()
        lon_val = group["longitude"].dropna()
        lat = round(float(lat_val.median()), 4) if not lat_val.empty else None
        lon = round(float(lon_val.median()), 4) if not lon_val.empty else None

        profile = STATE_PROFILE_BY_NAME[state]
        sqft_rate = (
            LOCATION_PRICE_PER_SQFT_INR[suggested_location]
            + profile.sqft_adj_inr
            + PIN_TIER_SQFT_ADJ_INR[pin_tier]
        )
        price_1000 = int(
            round(
                compute_baseline_price_inr(
                    1000, 2, 1, suggested_location, state, pin_tier
                ),
                -3,
            )
        )
        price_2000 = int(
            round(
                compute_baseline_price_inr(
                    2000, 3, 2, suggested_location, state, pin_tier
                ),
                -3,
            )
        )

        records.append(
            {
                "pincode": pin_str,
                "locality": localities or district,
                "district": district,
                "subdistrict": subdistrict,
                "state": state,
                "state_tier": profile.tier,
                "pin_tier": pin_tier,
                "suggested_location": suggested_location,
                "postal_zone": POSTAL_ZONES[pin_str[0]],
                "office_count": office_count,
                "latitude": lat,
                "longitude": lon,
                "estimated_sqft_rate_inr": sqft_rate,
                "estimated_1000sqft_2bhk_inr": price_1000,
                "estimated_2000sqft_3bhk_inr": price_2000,
            }
        )

    out_df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    return out_df


def refresh_existing_pincode_dataset(
    csv_path: Path = INDIA_PINCODES_CSV_PATH,
) -> pd.DataFrame:
    """Recompute suggested_location and INR estimates on an existing india_pincodes.csv."""
    df = pd.read_csv(
        csv_path,
        dtype={"pincode": str, "state": str, "pin_tier": str},
    )
    suggested_locations: list[str] = []
    sqft_rates: list[int] = []
    prices_1000: list[int] = []
    prices_2000: list[int] = []

    for row in df.itertuples(index=False):
        pin_str = str(row.pincode)
        pin_tier = str(row.pin_tier)
        state = str(row.state)
        office_count = int(row.office_count)
        loc = _suggest_location_from_pin_details(pin_str, pin_tier, office_count)
        profile = STATE_PROFILE_BY_NAME[state]
        rate = (
            LOCATION_PRICE_PER_SQFT_INR[loc]
            + profile.sqft_adj_inr
            + PIN_TIER_SQFT_ADJ_INR[pin_tier]
        )
        p1000 = int(round(compute_baseline_price_inr(1000, 2, 1, loc, state, pin_tier), -3))
        p2000 = int(round(compute_baseline_price_inr(2000, 3, 2, loc, state, pin_tier), -3))

        suggested_locations.append(loc)
        sqft_rates.append(rate)
        prices_1000.append(p1000)
        prices_2000.append(p2000)

    df["suggested_location"] = suggested_locations
    df["estimated_sqft_rate_inr"] = sqft_rates
    df["estimated_1000sqft_2bhk_inr"] = prices_1000
    df["estimated_2000sqft_3bhk_inr"] = prices_2000
    df.to_csv(csv_path, index=False)
    return df


def main() -> None:
    """Generate or refresh data/india_pincodes.csv and print distribution summary."""
    if RAW_GEONAMES_PATH.exists():
        df = build_all_india_pincode_dataset()
    elif INDIA_PINCODES_CSV_PATH.exists():
        df = refresh_existing_pincode_dataset()
    else:
        raise FileNotFoundError(
            f"Neither {RAW_GEONAMES_PATH} nor {INDIA_PINCODES_CSV_PATH} exists."
        )

    print(f"Updated {len(df)} unique Indian PIN codes at {INDIA_PINCODES_CSV_PATH}")
    print("\n=== PIN Tier Counts ===")
    print(df["pin_tier"].value_counts().to_string())
    print("\n=== Suggested Location Counts ===")
    print(df["suggested_location"].value_counts().to_string())
    print("\n=== State / UT Counts ===")
    print(f"Total States/UTs covered: {df['state'].nunique()}")


if __name__ == "__main__":
    main()

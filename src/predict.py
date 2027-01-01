"""Interactive CLI and programmatic interface for predicting Indian house prices by PIN code."""

import argparse
import math
from pathlib import Path
import pandas as pd
from sklearn.pipeline import Pipeline

try:
    from src.market_config import (
        STATE_PROFILE_BY_NAME,
        VALID_LOCATIONS,
        format_inr,
        normalize_location_category,
        normalize_state_name,
    )
    from src.persistence import DEFAULT_MODEL_PATH, load_pipeline
    from src.pincode_resolver import resolve_pincode
    from src.preprocessing import FEATURE_COLUMNS
except ImportError:
    from market_config import (
        STATE_PROFILE_BY_NAME,
        VALID_LOCATIONS,
        format_inr,
        normalize_location_category,
        normalize_state_name,
    )
    from persistence import DEFAULT_MODEL_PATH, load_pipeline
    from pincode_resolver import resolve_pincode
    from preprocessing import FEATURE_COLUMNS


DEFAULT_STATE = "Maharashtra"
DEFAULT_PINCODE = "400001"


def validate_house_inputs(
    area: float,
    bedrooms: int,
    bathrooms: int,
    location_category: str | None = None,
    state: str | None = None,
    pincode: str | int | None = None,
) -> dict[str, float | int | str | bool]:
    """Validate house features and resolve Indian PIN code, state, and locality tier."""
    if (
        isinstance(area, bool)
        or not isinstance(area, (int, float))
        or not math.isfinite(area)
        or area <= 0
    ):
        raise ValueError("Area must be a finite positive number (in sq ft).")
    if isinstance(bedrooms, bool) or not isinstance(bedrooms, int) or bedrooms < 1:
        raise ValueError("Bedrooms must be a whole number of at least 1.")
    if isinstance(bathrooms, bool) or not isinstance(bathrooms, int) or bathrooms < 1:
        raise ValueError("Bathrooms must be a whole number of at least 1.")

    if pincode is not None and str(pincode).strip() != "":
        pin_info = resolve_pincode(pincode)
        if state is not None and str(state).strip() != "":
            normalized_state = normalize_state_name(state)
            if normalized_state != pin_info.state:
                raise ValueError(
                    f"PIN code {pin_info.pincode} belongs to {pin_info.state}, not {normalized_state}."
                )
        resolved_state = pin_info.state
        resolved_location_raw = (
            location_category
            if location_category is not None and str(location_category).strip() != ""
            else pin_info.suggested_location
        )
    else:
        target_state = state if state is not None and str(state).strip() != "" else DEFAULT_STATE
        resolved_state = normalize_state_name(target_state)
        default_pin = STATE_PROFILE_BY_NAME[resolved_state].default_pincode
        pin_info = resolve_pincode(default_pin)
        resolved_location_raw = (
            location_category
            if location_category is not None and str(location_category).strip() != ""
            else "Urban"
        )

    if not isinstance(resolved_location_raw, str):
        raise ValueError("Location category must be a string.")

    normalized_location = normalize_location_category(resolved_location_raw)

    return {
        "area": float(area),
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "location_category": normalized_location,
        "state": resolved_state,
        "pincode": pin_info.pincode,
        "pin_tier": pin_info.pin_tier,
        "city_region": pin_info.city_region,
        "district": pin_info.district,
        "postal_zone": pin_info.postal_zone,
        "latitude": pin_info.latitude,
        "longitude": pin_info.longitude,
        "is_exact_locality": pin_info.is_exact_locality,
    }


def predict_house_price(
    area: float,
    bedrooms: int,
    bathrooms: int,
    location_category: str | None = None,
    state: str | None = None,
    pincode: str | int | None = None,
    model_path: Path = DEFAULT_MODEL_PATH,
    pipeline: Pipeline | None = None,
) -> float:
    """Validate inputs, resolve PIN/state tier, and return estimated INR selling price."""
    validated = validate_house_inputs(
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        location_category=location_category,
        state=state,
        pincode=pincode,
    )
    active_pipeline = pipeline if pipeline is not None else load_pipeline(model_path)

    model_row = {col: validated[col] for col in FEATURE_COLUMNS}
    input_df = pd.DataFrame([model_row], columns=FEATURE_COLUMNS)
    raw_prediction = float(active_pipeline.predict(input_df)[0])
    return max(0.0, raw_prediction)


def explain_house_price_breakdown(
    validated: dict[str, float | int | str | bool | None],
    model_path: Path = DEFAULT_MODEL_PATH,
    pipeline: Pipeline | None = None,
) -> list[dict[str, float | str]]:
    """Compute itemized INR contributions of Intercept, Area, Rooms, State, PIN Tier, and Location."""
    active_pipeline = pipeline if pipeline is not None else load_pipeline(model_path)
    preprocessor = active_pipeline.named_steps["preprocessor"]
    regressor = active_pipeline.named_steps["regressor"]
    coef_map = dict(zip(preprocessor.get_feature_names_out(), regressor.coef_))

    area = float(validated["area"])
    bedrooms = int(validated["bedrooms"])
    bathrooms = int(validated["bathrooms"])
    state = str(validated["state"])
    pin_tier = str(validated["pin_tier"])
    location = str(validated["location_category"])

    area_rate = float(coef_map.get("numeric__area", 0.0))
    bed_rate = float(coef_map.get("numeric__bedrooms", 0.0))
    bath_rate = float(coef_map.get("numeric__bathrooms", 0.0))

    return [
        {
            "key": "intercept",
            "label": "National Base Intercept",
            "detail": "Model baseline before feature adjustments",
            "amount": round(float(regressor.intercept_), 2),
        },
        {
            "key": "area",
            "label": "Living Area",
            "detail": f"{area:,.0f} sq ft × ₹{area_rate:,.0f}/sq ft",
            "amount": round(area * area_rate, 2),
        },
        {
            "key": "bedrooms",
            "label": "Bedrooms",
            "detail": f"{bedrooms} bedroom(s) × ₹{bed_rate:,.0f}",
            "amount": round(bedrooms * bed_rate, 2),
        },
        {
            "key": "bathrooms",
            "label": "Bathrooms",
            "detail": f"{bathrooms} bathroom(s) × ₹{bath_rate:,.0f}",
            "amount": round(bathrooms * bath_rate, 2),
        },
        {
            "key": "state",
            "label": f"State Effect ({state})",
            "detail": "Regional state/UT market premium or discount",
            "amount": round(float(coef_map.get(f"categorical__state_{state}", 0.0)), 2),
        },
        {
            "key": "pin_tier",
            "label": f"PIN Tier ({pin_tier})",
            "detail": f"Locality adjustment for PIN {validated['pincode']}",
            "amount": round(float(coef_map.get(f"categorical__pin_tier_{pin_tier}", 0.0)), 2),
        },
        {
            "key": "location",
            "label": f"PIN Category ({location})",
            "detail": "Auto-detected Urban / Semi-Urban / Rural tier",
            "amount": round(
                float(coef_map.get(f"categorical__location_category_{location}", 0.0)),
                2,
            ),
        },
    ]


def _prompt_positive_float(label: str) -> float:
    while True:
        raw = input(label).strip()
        try:
            value = float(raw)
            if math.isfinite(value) and value > 0:
                return value
        except ValueError:
            pass
        print("Invalid input. Please enter a positive number.")


def _prompt_positive_int(label: str) -> int:
    while True:
        raw = input(label).strip()
        try:
            value = int(raw)
            if value >= 1:
                return value
        except ValueError:
            pass
        print("Invalid input. Please enter a whole number of 1 or more.")


def _prompt_pincode() -> str:
    while True:
        raw = input("Enter 6-digit Indian PIN code (e.g. 400001, 560038, 110001): ").strip()
        try:
            info = resolve_pincode(raw)
            print(
                f"  -> Detected: {info.city_region} | {info.state} | "
                f"{info.pin_tier} (Suggested: {info.suggested_location})"
            )
            return info.pincode
        except ValueError as exc:
            print(str(exc))


def _prompt_location(default_location: str) -> str:
    options = "/".join(VALID_LOCATIONS)
    while True:
        raw = input(
            f"Enter location category ({options}) [press Enter for {default_location}]: "
        ).strip()
        if not raw:
            return default_location
        normalized = raw.title()
        if normalized in VALID_LOCATIONS:
            return normalized
        print(f"Invalid location. Please choose one of: {', '.join(VALID_LOCATIONS)}.")


def prompt_for_house_details() -> tuple[float, int, int, str, str]:
    """Prompt the user interactively; location category is auto-detected from PIN code."""
    print("=== Indian Home Sale Price Prediction System (PIN Code + INR) ===")
    pincode = _prompt_pincode()
    pin_info = resolve_pincode(pincode)
    area = _prompt_positive_float("Enter area (sq ft): ")
    bedrooms = _prompt_positive_int("Enter number of bedrooms: ")
    bathrooms = _prompt_positive_int("Enter number of bathrooms: ")
    location_category = pin_info.suggested_location
    print(f"Auto-detected Location Category: {location_category}")
    return area, bedrooms, bathrooms, location_category, pincode


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for non-interactive prediction."""
    parser = argparse.ArgumentParser(
        description="Predict the estimated selling price of a house in India (INR) by PIN code."
    )
    parser.add_argument("--area", type=float, help="House area in sq ft (> 0)")
    parser.add_argument("--bedrooms", type=int, help="Number of bedrooms (>= 1)")
    parser.add_argument("--bathrooms", type=int, help="Number of bathrooms (>= 1)")
    parser.add_argument(
        "--pincode",
        type=str,
        help="6-digit Indian PIN code (e.g. 400001, 560038, 110001, 800001)",
    )
    parser.add_argument(
        "--location",
        type=str,
        help=f"Optional location category ({', '.join(VALID_LOCATIONS)}); defaults from PIN tier",
    )
    parser.add_argument(
        "--state",
        type=str,
        help="Optional Indian state/UT (auto-detected when --pincode is provided)",
    )
    return parser.parse_args()


def main() -> None:
    """Collect house details (CLI flags or interactive prompt) and print estimated INR price."""
    args = parse_args()
    core_flags = [args.area, args.bedrooms, args.bathrooms]
    has_geo = args.pincode is not None or args.state is not None

    if all(v is not None for v in core_flags) and has_geo:
        area = args.area
        bedrooms = args.bedrooms
        bathrooms = args.bathrooms
        location_category = args.location
        state = args.state
        pincode = args.pincode
    elif any(v is not None for v in (*core_flags, args.pincode, args.state, args.location)):
        raise SystemExit(
            "Provide --area, --bedrooms, --bathrooms along with --pincode (or --state), "
            "or omit all flags for interactive mode."
        )
    else:
        area, bedrooms, bathrooms, location_category, pincode = prompt_for_house_details()
        state = None

    validated = validate_house_inputs(
        area=area,
        bedrooms=bedrooms,
        bathrooms=bathrooms,
        location_category=location_category,
        state=state,
        pincode=pincode,
    )
    estimated_price = predict_house_price(
        area=float(validated["area"]),
        bedrooms=int(validated["bedrooms"]),
        bathrooms=int(validated["bathrooms"]),
        location_category=str(validated["location_category"]),
        state=str(validated["state"]),
        pincode=str(validated["pincode"]),
    )

    print("\n--- Property Details ---")
    print(f"PIN Code:          {validated['pincode']} ({validated['postal_zone']})")
    print(f"Locality / Region: {validated['city_region']}")
    print(f"PIN Tier:          {validated['pin_tier']}")
    print(f"State / UT:        {validated['state']}")
    print(f"Location Category: {validated['location_category']}")
    print(f"Area:              {validated['area']:,.0f} sq ft")
    print(f"Bedrooms:          {validated['bedrooms']}")
    print(f"Bathrooms:         {validated['bathrooms']}")
    print(f"Estimated Price:   {format_inr(estimated_price, ascii_safe=True)}")


if __name__ == "__main__":
    main()

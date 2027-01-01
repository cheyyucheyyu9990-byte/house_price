"""FastAPI backend serving Indian PIN-code & state ML predictions (INR) and analytics."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline

try:
    from src.evaluate import evaluate_model, extract_coefficients
    from src.market_config import (
        PIN_TIERS,
        STATE_PROFILE_BY_NAME,
        VALID_LOCATIONS,
        VALID_STATES,
    )
    from src.model import train_pipeline
    from src.persistence import DEFAULT_MODEL_PATH, load_pipeline
    from src.pincode_resolver import (
        get_featured_pincodes,
        load_pincode_directory,
        resolve_pincode,
        search_pincodes,
    )
    from src.predict import (
        explain_house_price_breakdown,
        predict_house_price,
        validate_house_inputs,
    )
    from src.preprocessing import FEATURE_COLUMNS, load_features_and_target
    from src.split_data import split_train_test
except ImportError:
    from evaluate import evaluate_model, extract_coefficients
    from market_config import (
        PIN_TIERS,
        STATE_PROFILE_BY_NAME,
        VALID_LOCATIONS,
        VALID_STATES,
    )
    from model import train_pipeline
    from persistence import DEFAULT_MODEL_PATH, load_pipeline
    from pincode_resolver import (
        get_featured_pincodes,
        load_pincode_directory,
        resolve_pincode,
        search_pincodes,
    )
    from predict import (
        explain_house_price_breakdown,
        predict_house_price,
        validate_house_inputs,
    )
    from preprocessing import FEATURE_COLUMNS, load_features_and_target
    from split_data import split_train_test


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "houses.csv"
FRONTEND_DIR = PROJECT_ROOT / "frontend"

FEATURE_LABELS = {
    "numeric__area": "Area (per sq ft)",
    "numeric__bedrooms": "Bedrooms (each)",
    "numeric__bathrooms": "Bathrooms (each)",
    "categorical__location_category_Urban": "Location: Urban",
    "categorical__location_category_Semi-Urban": "Location: Semi-Urban",
    "categorical__location_category_Rural": "Location: Rural",
    **{f"categorical__pin_tier_{tier}": f"PIN Tier: {tier}" for tier in PIN_TIERS},
    **{f"categorical__state_{state}": f"State/UT: {state}" for state in VALID_STATES},
}


class PredictRequest(BaseModel):
    """Input payload for Indian PIN-code house price prediction."""

    area: float = Field(..., description="House area in sq ft (> 0)")
    bedrooms: int = Field(..., description="Number of bedrooms (>= 1)")
    bathrooms: int = Field(..., description="Number of bathrooms (>= 1)")
    location_category: str | None = Field(
        None,
        description="Urban, Semi-Urban, or Rural (optional; auto-detected from PIN code if omitted)",
    )
    state: str | None = Field(
        None,
        description="Indian state or UT (auto-detected when pincode is provided)",
    )
    pincode: str | None = Field(
        None,
        description="6-digit Indian PIN code (e.g. 400001, 560038, 110001)",
    )


class LocationComparison(BaseModel):
    """Estimated INR price for a specific location category."""

    location_category: str
    estimated_price: float


class PincodeComparison(BaseModel):
    """Estimated INR price for a benchmark Indian PIN code."""

    pincode: str
    state: str
    city_region: str
    pin_tier: str
    estimated_price: float


class StateComparison(BaseModel):
    """Estimated INR price for a specific Indian state or union territory."""

    state: str
    tier: str
    default_pincode: str
    estimated_price: float


class CostBreakdownItem(BaseModel):
    """Itemized INR contribution of a feature to the final prediction."""

    key: str
    label: str
    detail: str
    amount: float


class PredictResponse(BaseModel):
    """Prediction response with resolved PIN details and INR comparisons."""

    currency: str
    input: dict[str, float | int | str | bool | None]
    estimated_price: float
    price_per_sqft: float
    cost_breakdown: list[CostBreakdownItem]
    location_comparisons: list[LocationComparison]
    pincode_comparisons: list[PincodeComparison]
    state_comparisons: list[StateComparison]


@lru_cache(maxsize=1)
def get_pipeline() -> Pipeline:
    """Load the serialized Scikit-learn pipeline, or train in memory if absent."""
    if DEFAULT_MODEL_PATH.exists():
        return load_pipeline(DEFAULT_MODEL_PATH)
    pipeline, *_ = train_pipeline(DATA_PATH)
    return pipeline


@lru_cache(maxsize=1)
def get_dashboard_data() -> dict[str, Any]:
    """Compute and cache model metrics, coefficients, and Indian PIN/state market summary."""
    pipeline = get_pipeline()
    X, y = load_features_and_target(DATA_PATH)
    _, X_test, _, y_test = split_train_test(X, y)

    metrics = evaluate_model(pipeline, X_test, y_test)
    coef_df = extract_coefficients(pipeline)
    intercept = float(pipeline.named_steps["regressor"].intercept_)

    df = pd.read_csv(DATA_PATH, dtype={"pincode": str})
    location_stats = (
        df.groupby("location_category")["price"]
        .agg(count="count", mean_price="mean", min_price="min", max_price="max")
        .reindex(list(VALID_LOCATIONS))
        .reset_index()
    )
    pin_tier_stats = (
        df.groupby("pin_tier")["price"]
        .agg(count="count", mean_price="mean", min_price="min", max_price="max")
        .reindex(list(PIN_TIERS))
        .reset_index()
    )
    state_stats = (
        df.groupby("state")["price"]
        .agg(count="count", mean_price="mean", min_price="min", max_price="max")
        .reindex(list(VALID_STATES))
        .reset_index()
        .sort_values(by="mean_price", ascending=False)
    )

    return {
        "model_info": {
            "algorithm": "Linear Regression (Scikit-learn)",
            "currency": "INR",
            "features": list(FEATURE_COLUMNS),
            "valid_locations": list(VALID_LOCATIONS),
            "valid_states": list(VALID_STATES),
            "pin_tiers": list(PIN_TIERS),
            "state_tiers": {
                state: STATE_PROFILE_BY_NAME[state].tier for state in VALID_STATES
            },
            "default_pincodes": {
                state: STATE_PROFILE_BY_NAME[state].default_pincode
                for state in VALID_STATES
            },
            "featured_pincodes": get_featured_pincodes(),
            "intercept": round(intercept, 2),
        },
        "metrics": {
            "mae": round(metrics["mae"], 2),
            "rmse": round(metrics["rmse"], 2),
            "r2": round(metrics["r2"], 4),
        },
        "coefficients": [
            {
                "feature": row["feature"],
                "label": FEATURE_LABELS.get(row["feature"], row["feature"]),
                "coefficient": round(float(row["coefficient"]), 2),
            }
            for _, row in coef_df.iterrows()
        ],
        "dataset_summary": {
            "total_rows": int(len(df)),
            "total_states": int(df["state"].nunique()),
            "total_pincodes": int(df["pincode"].nunique()),
            "directory_pincodes": int(len(load_pincode_directory())),
            "area_min": int(df["area"].min()),
            "area_max": int(df["area"].max()),
            "area_mean": round(float(df["area"].mean()), 1),
            "price_min": int(df["price"].min()),
            "price_max": int(df["price"].max()),
            "price_mean": round(float(df["price"].mean()), 2),
            "location_breakdown": [
                {
                    "location_category": str(row["location_category"]),
                    "count": int(row["count"]),
                    "mean_price": round(float(row["mean_price"]), 2),
                    "min_price": int(row["min_price"]),
                    "max_price": int(row["max_price"]),
                }
                for _, row in location_stats.iterrows()
            ],
            "pin_tier_breakdown": [
                {
                    "pin_tier": str(row["pin_tier"]),
                    "count": int(row["count"]),
                    "mean_price": round(float(row["mean_price"]), 2),
                    "min_price": int(row["min_price"]),
                    "max_price": int(row["max_price"]),
                }
                for _, row in pin_tier_stats.iterrows()
            ],
            "state_breakdown": [
                {
                    "state": str(row["state"]),
                    "tier": STATE_PROFILE_BY_NAME[str(row["state"])].tier,
                    "default_pincode": STATE_PROFILE_BY_NAME[str(row["state"])].default_pincode,
                    "count": int(row["count"]),
                    "mean_price": round(float(row["mean_price"]), 2),
                    "min_price": int(row["min_price"]),
                    "max_price": int(row["max_price"]),
                }
                for _, row in state_stats.iterrows()
            ],
            "sample_rows": df.head(15).to_dict(orient="records"),
        },
    }


app = FastAPI(
    title="Indian Home Sale Price Prediction API (PIN Code + INR)",
    description="REST API for predicting Indian house prices by 6-digit PIN code and state in INR.",
    version="3.0.0",
)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    """Verify the saved model artifact is available and loaded."""
    try:
        get_pipeline()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": "ok",
        "model_loaded": True,
        "model_file": (
            DEFAULT_MODEL_PATH.name
            if DEFAULT_MODEL_PATH.exists()
            else "in-memory-trained"
        ),
        "currency": "INR",
    }


@app.get("/api/pincodes/search")
def search_india_pincodes(q: str = "", limit: int = 12) -> dict[str, Any]:
    """Search across all Indian PIN codes by PIN prefix, locality, district, or state."""
    safe_limit = max(1, min(limit, 30))
    return {
        "query": q,
        "results": search_pincodes(q, limit=safe_limit),
    }


@app.get("/api/pincode/{pincode}")
def lookup_pincode(pincode: str) -> dict[str, Any]:
    """Resolve an Indian 6-digit PIN code to its State/UT, locality, and pricing tier."""
    try:
        info = resolve_pincode(pincode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "pincode": info.pincode,
        "state": info.state,
        "state_tier": STATE_PROFILE_BY_NAME[info.state].tier,
        "district": info.district,
        "subdistrict": info.subdistrict,
        "city_region": info.city_region,
        "pin_tier": info.pin_tier,
        "suggested_location": info.suggested_location,
        "postal_zone": info.postal_zone,
        "latitude": info.latitude,
        "longitude": info.longitude,
        "is_exact_locality": info.is_exact_locality,
    }


@app.get("/api/dashboard-data")
def dashboard_data() -> dict[str, Any]:
    """Return cached model evaluation metrics, coefficients, and Indian market summary."""
    try:
        return get_dashboard_data()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    """Validate house features + PIN code and predict INR price across India."""
    try:
        validated = validate_house_inputs(
            area=payload.area,
            bedrooms=payload.bedrooms,
            bathrooms=payload.bathrooms,
            location_category=payload.location_category,
            state=payload.state,
            pincode=payload.pincode,
        )
        pipeline = get_pipeline()
        estimated_price = predict_house_price(
            area=float(validated["area"]),
            bedrooms=int(validated["bedrooms"]),
            bathrooms=int(validated["bathrooms"]),
            location_category=str(validated["location_category"]),
            state=str(validated["state"]),
            pincode=str(validated["pincode"]),
            pipeline=pipeline,
        )
        cost_breakdown = [
            CostBreakdownItem(**item)
            for item in explain_house_price_breakdown(validated, pipeline=pipeline)
        ]
        location_comparisons = [
            LocationComparison(
                location_category=loc,
                estimated_price=round(
                    predict_house_price(
                        area=float(validated["area"]),
                        bedrooms=int(validated["bedrooms"]),
                        bathrooms=int(validated["bathrooms"]),
                        location_category=loc,
                        state=str(validated["state"]),
                        pincode=str(validated["pincode"]),
                        pipeline=pipeline,
                    ),
                    2,
                ),
            )
            for loc in VALID_LOCATIONS
        ]

        # Compare across featured Indian PIN codes + the user's active PIN code
        benchmark_items = get_featured_pincodes()
        active_pin = str(validated["pincode"])
        if all(item["pincode"] != active_pin for item in benchmark_items):
            benchmark_items.append(
                {
                    "pincode": active_pin,
                    "state": str(validated["state"]),
                    "city_region": str(validated["city_region"]),
                    "pin_tier": str(validated["pin_tier"]),
                }
            )
        pin_input_df = pd.DataFrame(
            [
                {
                    "area": validated["area"],
                    "bedrooms": validated["bedrooms"],
                    "bathrooms": validated["bathrooms"],
                    "location_category": validated["location_category"],
                    "state": item["state"],
                    "pin_tier": item["pin_tier"],
                }
                for item in benchmark_items
            ],
            columns=FEATURE_COLUMNS,
        )
        pin_preds = pipeline.predict(pin_input_df)
        pincode_comparisons = sorted(
            [
                PincodeComparison(
                    pincode=item["pincode"],
                    state=item["state"],
                    city_region=item["city_region"],
                    pin_tier=item["pin_tier"],
                    estimated_price=round(max(0.0, float(pred)), 2),
                )
                for item, pred in zip(benchmark_items, pin_preds)
            ],
            key=lambda entry: entry.estimated_price,
            reverse=True,
        )

        # Batch state comparisons holding the active PIN tier & location constant
        state_input_df = pd.DataFrame(
            [
                {
                    "area": validated["area"],
                    "bedrooms": validated["bedrooms"],
                    "bathrooms": validated["bathrooms"],
                    "location_category": validated["location_category"],
                    "state": state_name,
                    "pin_tier": validated["pin_tier"],
                }
                for state_name in VALID_STATES
            ],
            columns=FEATURE_COLUMNS,
        )
        state_preds = pipeline.predict(state_input_df)
        state_comparisons = sorted(
            [
                StateComparison(
                    state=state_name,
                    tier=STATE_PROFILE_BY_NAME[state_name].tier,
                    default_pincode=STATE_PROFILE_BY_NAME[state_name].default_pincode,
                    estimated_price=round(max(0.0, float(pred)), 2),
                )
                for state_name, pred in zip(VALID_STATES, state_preds)
            ],
            key=lambda item: item.estimated_price,
            reverse=True,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return PredictResponse(
        currency="INR",
        input=validated,
        estimated_price=round(estimated_price, 2),
        price_per_sqft=round(estimated_price / float(validated["area"]), 2),
        cost_breakdown=cost_breakdown,
        location_comparisons=location_comparisons,
        pincode_comparisons=pincode_comparisons,
        state_comparisons=state_comparisons,
    )


if not FRONTEND_DIR.exists():
    FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")

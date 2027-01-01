"""End-to-end tests for the all-India 19,238 PIN-code & state house price prediction system."""

import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from src.api import app
from src.eda import run_eda
from src.evaluate import evaluate_model, extract_coefficients
from src.market_config import PIN_TIERS, VALID_STATES
from src.model import build_model_pipeline, train_pipeline
from src.persistence import DEFAULT_MODEL_PATH, load_pipeline, save_pipeline
from src.pincode_resolver import (
    INDIA_PINCODES_CSV_PATH,
    resolve_pincode,
    search_pincodes,
)
from src.predict import predict_house_price, validate_house_inputs
from src.preprocessing import build_preprocessor, load_features_and_target
from src.split_data import split_train_test


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "houses.csv"


class TestHousePricePredictionSystem(unittest.TestCase):
    """Verify full India PIN directory, dataset, ML pipeline, API, and CLI."""

    def test_phase1_workspace_structure(self) -> None:
        for rel in (
            "data",
            "data/india_pincodes.csv",
            "models",
            "src",
            "requirements.txt",
            ".gitignore",
            "README.md",
        ):
            self.assertTrue((PROJECT_ROOT / rel).exists(), f"Missing {rel}")

    def test_all_india_pincode_directory_and_resolver(self) -> None:
        pin_df = pd.read_csv(INDIA_PINCODES_CSV_PATH, dtype={"pincode": str})
        self.assertGreater(len(pin_df), 19_000)
        self.assertEqual(pin_df["pincode"].nunique(), len(pin_df))
        self.assertEqual(set(pin_df["state"].unique()), set(VALID_STATES))
        self.assertEqual(set(pin_df["pin_tier"].unique()), set(PIN_TIERS))
        self.assertTrue((pin_df["estimated_sqft_rate_inr"] > 0).all())
        self.assertTrue((pin_df["estimated_1000sqft_2bhk_inr"] > 0).all())
        self.assertTrue((pin_df["estimated_2000sqft_3bhk_inr"] > 0).all())

        # Exact localities & metros
        mumbai = resolve_pincode("400001")
        self.assertEqual(mumbai.state, "Maharashtra")
        self.assertEqual(mumbai.pin_tier, "Prime Metro Core")
        self.assertTrue(mumbai.is_exact_locality)
        self.assertIsNotNone(mumbai.latitude)

        blr = resolve_pincode("560038")
        self.assertEqual(blr.state, "Karnataka")
        self.assertEqual(blr.pin_tier, "Prime Metro Core")

        # Overlapping state/UT postal prefixes resolved from directory
        self.assertEqual(resolve_pincode("248001").state, "Uttarakhand")
        self.assertEqual(resolve_pincode("250001").state, "Uttar Pradesh")
        self.assertEqual(resolve_pincode("160017").state, "Chandigarh")
        self.assertEqual(resolve_pincode("160062").state, "Punjab")
        self.assertEqual(resolve_pincode("403001").state, "Goa")
        self.assertEqual(resolve_pincode("834001").state, "Jharkhand")
        self.assertEqual(resolve_pincode("800001").state, "Bihar")
        self.assertEqual(resolve_pincode("737101").state, "Sikkim")
        self.assertEqual(resolve_pincode("700016").state, "West Bengal")
        self.assertEqual(resolve_pincode("194101").state, "Ladakh")
        self.assertEqual(resolve_pincode("190001").state, "Jammu & Kashmir")
        self.assertEqual(resolve_pincode("795001").state, "Manipur")
        self.assertEqual(resolve_pincode("744101").state, "Andaman & Nicobar Islands")
        self.assertEqual(resolve_pincode("682555").state, "Lakshadweep")
        self.assertEqual(resolve_pincode("605001").state, "Puducherry")
        self.assertEqual(
            resolve_pincode("396210").state,
            "Dadra & Nagar Haveli and Daman & Diu",
        )

        # Shivamogga District HQ -> Semi-Urban vs Rural circle -> Rural
        shivamogga_town = resolve_pincode("577201")
        self.assertEqual(shivamogga_town.state, "Karnataka")
        self.assertEqual(shivamogga_town.pin_tier, "District Town")
        self.assertEqual(shivamogga_town.suggested_location, "Semi-Urban")

        rural_shivamogga = resolve_pincode("577204")
        self.assertEqual(rural_shivamogga.state, "Karnataka")
        self.assertEqual(rural_shivamogga.pin_tier, "Regional / Rural PIN")
        self.assertEqual(rural_shivamogga.suggested_location, "Rural")

        # Real rural Bihar PIN resolved with actual district from directory
        rural_bihar = resolve_pincode("843302")
        self.assertEqual(rural_bihar.state, "Bihar")
        self.assertEqual(rural_bihar.pin_tier, "Regional / Rural PIN")
        self.assertEqual(rural_bihar.suggested_location, "Rural")
        self.assertTrue(rural_bihar.is_exact_locality)
        self.assertNotEqual(rural_bihar.district, "")

        # Search by place/locality name
        bandra_hits = search_pincodes("Bandra")
        self.assertTrue(any(item["pincode"] == "400050" for item in bandra_hits))

        # Invalid PINs rejected cleanly
        for bad_pin in ("12345", "1234567", "000001", "900001", "550001", "40000A", True):
            with self.subTest(bad_pin=bad_pin):
                with self.assertRaises(ValueError):
                    resolve_pincode(bad_pin)  # type: ignore[arg-type]

    def test_phase2_dataset_schema_and_integrity(self) -> None:
        self.assertTrue(DATA_PATH.exists())
        pin_df = pd.read_csv(INDIA_PINCODES_CSV_PATH, dtype={"pincode": str})
        df = pd.read_csv(DATA_PATH, dtype={"pincode": str})
        self.assertEqual(len(df), len(pin_df))
        self.assertEqual(df["pincode"].nunique(), len(pin_df))
        self.assertEqual(
            list(df.columns),
            [
                "area",
                "bedrooms",
                "bathrooms",
                "location_category",
                "state",
                "pincode",
                "pin_tier",
                "price",
            ],
        )
        self.assertEqual(int(df.isna().sum().sum()), 0)
        self.assertTrue((df["area"] > 0).all())
        self.assertTrue((df["bedrooms"] >= 1).all())
        self.assertTrue((df["bathrooms"] >= 1).all())
        self.assertTrue((df["price"] >= 1_200_000).all())
        self.assertEqual(set(df["location_category"].unique()), {"Urban", "Semi-Urban", "Rural"})
        self.assertEqual(len(VALID_STATES), 36)
        self.assertEqual(set(df["state"].unique()), set(VALID_STATES))
        self.assertEqual(set(df["pin_tier"].unique()), set(PIN_TIERS))

    def test_phase3_eda_runs_cleanly(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            run_eda(DATA_PATH)
        output = buf.getvalue()
        self.assertIn("Location Category Distribution", output)
        self.assertIn("State Distribution", output)
        self.assertIn("PIN Locality Tier Distribution", output)
        self.assertIn("Correlation Matrix", output)

    def test_phase4_preprocessing_and_missing_column_guard(self) -> None:
        X, y = load_features_and_target(DATA_PATH)
        self.assertGreater(len(X), 19_000)
        self.assertEqual(X.shape[1], 6)
        self.assertEqual(len(y), len(X))

        preprocessor = build_preprocessor()
        transformed = preprocessor.fit_transform(X)
        # 3 numeric + 3 location + 36 states + 5 pin_tiers = 47
        self.assertEqual(transformed.shape, (len(X), 47))
        self.assertFalse(np.isnan(transformed).any())

        unseen_row = pd.DataFrame(
            [
                {
                    "area": 1600,
                    "bedrooms": 3,
                    "bathrooms": 2,
                    "location_category": "Coastal",
                    "state": "Unknown",
                    "pin_tier": "Custom",
                }
            ]
        )
        self.assertEqual(preprocessor.transform(unseen_row).shape, (1, 47))

        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_csv = Path(tmp_dir) / "bad.csv"
            pd.DataFrame({"area": [1200], "price": [5000000]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                load_features_and_target(bad_csv)

    def test_phase5_train_test_split(self) -> None:
        X, y = load_features_and_target(DATA_PATH)
        X_train, X_test, y_train, y_test = split_train_test(X, y)
        self.assertEqual(len(X_train) + len(X_test), len(X))
        self.assertAlmostEqual(len(X_test) / len(X), 0.2, places=2)
        self.assertTrue(set(X_train.index).isdisjoint(set(X_test.index)))
        self.assertEqual(set(X_train["state"]), set(VALID_STATES))
        self.assertEqual(set(X_test["state"]), set(VALID_STATES))
        self.assertEqual(set(X_train["pin_tier"]), set(PIN_TIERS))
        self.assertEqual(set(X_test["pin_tier"]), set(PIN_TIERS))

    def test_phase6_and_7_model_training_and_evaluation(self) -> None:
        pipeline, _, X_test, _, y_test = train_pipeline(DATA_PATH)
        self.assertIsInstance(pipeline.named_steps["regressor"], LinearRegression)

        metrics = evaluate_model(pipeline, X_test, y_test)
        self.assertGreater(metrics["r2"], 0.90)
        self.assertGreater(metrics["mae"], 0.0)
        self.assertGreater(metrics["rmse"], 0.0)

        coef_df = extract_coefficients(pipeline)
        coef_map = dict(zip(coef_df["feature"], coef_df["coefficient"]))
        self.assertGreater(coef_map["numeric__area"], 0.0)
        self.assertGreater(
            coef_map["categorical__location_category_Urban"],
            coef_map["categorical__location_category_Semi-Urban"],
        )
        self.assertGreater(
            coef_map["categorical__location_category_Semi-Urban"],
            coef_map["categorical__location_category_Rural"],
        )
        self.assertGreater(
            coef_map["categorical__pin_tier_Prime Metro Core"],
            coef_map["categorical__pin_tier_Metro Urban"],
        )
        self.assertGreater(
            coef_map["categorical__pin_tier_Metro Urban"],
            coef_map["categorical__pin_tier_Tier-2 City Hub"],
        )
        self.assertGreater(
            coef_map["categorical__pin_tier_Tier-2 City Hub"],
            coef_map["categorical__pin_tier_District Town"],
        )
        self.assertGreater(
            coef_map["categorical__pin_tier_District Town"],
            coef_map["categorical__pin_tier_Regional / Rural PIN"],
        )

    def test_phase8_persistence_roundtrip(self) -> None:
        self.assertTrue(DEFAULT_MODEL_PATH.exists())
        pipeline = build_model_pipeline()
        X, y = load_features_and_target(DATA_PATH)
        pipeline.fit(X, y)

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_model = Path(tmp_dir) / "test_model.joblib"
            save_pipeline(pipeline, temp_model)
            reloaded = load_pipeline(temp_model)
            self.assertTrue(np.allclose(pipeline.predict(X), reloaded.predict(X)))

            with self.assertRaises(FileNotFoundError):
                load_pipeline(Path(tmp_dir) / "does_not_exist.joblib")

    def test_phase9_and_10_predictions_and_edge_cases(self) -> None:
        rural_mh = predict_house_price(2000, 3, 2, "Rural", pincode="442305")
        nagpur_mh = predict_house_price(2000, 3, 2, "Semi-Urban", pincode="440001")
        pune_mh = predict_house_price(2000, 3, 2, "Urban", pincode="411001")
        south_mumbai = predict_house_price(2000, 3, 2, "Urban", pincode="400001")
        self.assertLess(rural_mh, nagpur_mh)
        self.assertLess(nagpur_mh, pune_mh)
        self.assertLess(pune_mh, south_mumbai)

        # Auto-detection of Urban, Semi-Urban, and Rural from PIN code
        auto_urban = validate_house_inputs(1800, 3, 2, pincode="560038")
        self.assertEqual(auto_urban["state"], "Karnataka")
        self.assertEqual(auto_urban["pin_tier"], "Prime Metro Core")
        self.assertEqual(auto_urban["location_category"], "Urban")

        auto_semi = validate_house_inputs(1600, 3, 2, pincode="577201")
        self.assertEqual(auto_semi["location_category"], "Semi-Urban")

        auto_rural = validate_house_inputs(1200, 2, 1, pincode="577204")
        self.assertEqual(auto_rural["location_category"], "Rural")

        # Legacy "Suburban" alias maps cleanly to "Semi-Urban"
        self.assertEqual(
            validate_house_inputs(1600, 3, 2, "suburban", pincode="577201")["location_category"],
            "Semi-Urban",
        )

        with self.assertRaises(ValueError):
            validate_house_inputs(1800, 3, 2, "Urban", state="Bihar", pincode="400001")

        invalid_cases = [
            (-500, 2, 1, "Urban", None, "400001"),
            (0, 2, 1, "Urban", None, "400001"),
            (1500, 0, 1, "Urban", None, "400001"),
            (1500, 2, 0, "Urban", None, "400001"),
            (1500, 2, 1, "Mars", None, "400001"),
            (1500, 2, 1, "Urban", "Atlantis", None),
            (1500, 2, 1, "Urban", None, "999999"),
        ]
        for area, beds, baths, loc, st, pin in invalid_cases:
            with self.subTest(area=area, loc=loc, st=st, pin=pin):
                with self.assertRaises(ValueError):
                    validate_house_inputs(area, beds, baths, loc, state=st, pincode=pin)

    def test_phase10_cli_end_to_end(self) -> None:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "src.predict",
                "--area",
                "2000",
                "--bedrooms",
                "3",
                "--bathrooms",
                "2",
                "--pincode",
                "560038",
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("PIN Code:          560038", result.stdout)
        self.assertIn("State / UT:        Karnataka", result.stdout)
        self.assertIn("PIN Tier:          Prime Metro Core", result.stdout)
        self.assertNotIn("$", result.stdout)
        self.assertTrue("₹" in result.stdout or "INR " in result.stdout)

        partial_args = subprocess.run(
            [sys.executable, "-m", "src.predict", "--area", "2000"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(partial_args.returncode, 0)

    def test_frontend_api_and_static_assets(self) -> None:
        client = TestClient(app)

        home_res = client.get("/")
        self.assertEqual(home_res.status_code, 200)
        self.assertIn("pin-search-input", home_res.text)
        self.assertIn("pincode-input", home_res.text)
        self.assertIn("state-input", home_res.text)
        self.assertIn("cost-breakdown-section", home_res.text)
        self.assertIn("₹--", home_res.text)
        for removed_id in (
            "kpi-grid",
            "pincode-comparison-chart",
            "state-comparison-chart",
            "coefficients-list",
            "pin-tier-breakdown",
            "state-breakdown",
            "sample-houses-tbody",
        ):
            self.assertNotIn(removed_id, home_res.text)

        js_res = client.get("/app.js")
        self.assertEqual(js_res.status_code, 200)
        self.assertIn("/api/pincodes/search", js_res.text)
        self.assertIn("/api/pincode/", js_res.text)
        self.assertIn("en-IN", js_res.text)

        # Directory search endpoint
        search_res = client.get("/api/pincodes/search?q=Koramangala")
        self.assertEqual(search_res.status_code, 200)
        search_results = search_res.json()["results"]
        self.assertTrue(any(item["pincode"] == "560034" for item in search_results))

        # PIN lookup endpoint
        pin_res = client.get("/api/pincode/500032")
        self.assertEqual(pin_res.status_code, 200)
        pin_data = pin_res.json()
        self.assertEqual(pin_data["state"], "Telangana")
        self.assertEqual(pin_data["pin_tier"], "Prime Metro Core")
        self.assertNotEqual(pin_data["district"], "")

        bad_pin_res = client.get("/api/pincode/999999")
        self.assertEqual(bad_pin_res.status_code, 400)

        # Health & Dashboard Analytics endpoints
        health_res = client.get("/api/health")
        self.assertEqual(health_res.status_code, 200)
        self.assertTrue(health_res.json()["model_loaded"])
        self.assertEqual(health_res.json()["currency"], "INR")

        dash_res = client.get("/api/dashboard-data")
        self.assertEqual(dash_res.status_code, 200)
        dash = dash_res.json()
        self.assertEqual(dash["model_info"]["currency"], "INR")
        self.assertEqual(len(dash["model_info"]["valid_states"]), 36)
        self.assertEqual(len(dash["model_info"]["pin_tiers"]), 5)
        self.assertGreater(dash["metrics"]["r2"], 0.90)
        self.assertEqual(len(dash["coefficients"]), 47)
        self.assertGreater(dash["dataset_summary"]["total_rows"], 19_000)
        self.assertGreater(dash["dataset_summary"]["directory_pincodes"], 19_000)
        self.assertEqual(len(dash["dataset_summary"]["pin_tier_breakdown"]), 5)

        # Valid PIN-based prediction
        pred_res = client.post(
            "/api/predict",
            json={
                "area": 2000,
                "bedrooms": 3,
                "bathrooms": 2,
                "location_category": "urban",
                "pincode": "400001",
            },
        )
        self.assertEqual(pred_res.status_code, 200)
        pred = pred_res.json()
        self.assertEqual(pred["currency"], "INR")
        self.assertEqual(pred["input"]["pincode"], "400001")
        self.assertEqual(pred["input"]["state"], "Maharashtra")
        self.assertEqual(pred["input"]["pin_tier"], "Prime Metro Core")
        self.assertGreater(pred["estimated_price"], 10_000_000)
        self.assertEqual(len(pred["cost_breakdown"]), 7)
        breakdown_sum = sum(item["amount"] for item in pred["cost_breakdown"])
        self.assertAlmostEqual(breakdown_sum, pred["estimated_price"], delta=1.0)
        self.assertGreaterEqual(len(pred["pincode_comparisons"]), 12)
        self.assertEqual(len(pred["state_comparisons"]), 36)

        # Auto-detected prediction without location_category (Semi-Urban & Rural)
        semi_res = client.post(
            "/api/predict",
            json={"area": 1600, "bedrooms": 3, "bathrooms": 2, "pincode": "577201"},
        )
        self.assertEqual(semi_res.status_code, 200)
        self.assertEqual(semi_res.json()["input"]["location_category"], "Semi-Urban")

        rural_res = client.post(
            "/api/predict",
            json={"area": 1200, "bedrooms": 2, "bathrooms": 1, "pincode": "577204"},
        )
        self.assertEqual(rural_res.status_code, 200)
        self.assertEqual(rural_res.json()["input"]["location_category"], "Rural")

        # Invalid payload -> 400
        for bad_payload in (
            {"area": 2000, "bedrooms": 3, "bathrooms": 2, "pincode": "999999"},
            {"area": 2000, "bedrooms": 3, "bathrooms": 2, "pincode": "400001", "state": "Bihar"},
            {"area": -200, "bedrooms": 3, "bathrooms": 2, "pincode": "400001"},
        ):
            with self.subTest(bad_payload=bad_payload):
                err_res = client.post("/api/predict", json=bad_payload)
                self.assertEqual(err_res.status_code, 400)

    def test_root_entrypoint_and_in_memory_fallback(self) -> None:
        from main import app as root_app
        from src import api as api_module

        self.assertIs(root_app, app)
        root_client = TestClient(root_app)
        self.assertEqual(root_client.get("/api/health").status_code, 200)

        with patch.object(api_module, "DEFAULT_MODEL_PATH", PROJECT_ROOT / "models" / "missing.joblib"):
            api_module.get_pipeline.cache_clear()
            try:
                fallback_pipeline = api_module.get_pipeline()
                sample = pd.DataFrame(
                    [
                        {
                            "area": 2000,
                            "bedrooms": 3,
                            "bathrooms": 2,
                            "location_category": "Urban",
                            "state": "Maharashtra",
                            "pin_tier": "Prime Metro Core",
                        }
                    ]
                )
                self.assertGreater(float(fallback_pipeline.predict(sample)[0]), 10_000_000)
            finally:
                api_module.get_pipeline.cache_clear()


if __name__ == "__main__":
    unittest.main()

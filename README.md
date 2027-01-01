# Indian Home Sale Price Prediction System (All-India 19,238 PIN Codes + INR)

An AI-based supervised regression application built with Python and Scikit-learn that predicts a house's estimated selling price in **Indian Rupees (INR / ₹)** across **all 19,238 active Indian PIN codes** and **all 36 Indian States & Union Territories**.

## Datasets & PIN Tier Classification
1. **`data/india_pincodes.csv`** (`19,238` unique Indian PIN codes derived from the open GeoNames India postal directory, CC BY 4.0):
   - Includes `pincode`, `locality`, `district`, `subdistrict`, `state`, `state_tier`, `pin_tier`, `suggested_location`, `postal_zone`, `office_count`, `latitude`, `longitude`, `estimated_sqft_rate_inr`, `estimated_1000sqft_2bhk_inr`, and `estimated_2000sqft_3bhk_inr`.
   - Classifies every PIN code into one of 5 locality tiers:
     - `Prime Metro Core` (`136` PINs — `Urban`)
     - `Metro Urban` (`714` PINs — `Urban`)
     - `Tier-2 City Hub` (`1,644` PINs — `Urban` core / `Semi-Urban` outer)
     - `District Town` (`3,697` PINs — `Semi-Urban`)
     - `Regional / Rural PIN` (`13,047` PINs — `Rural`)
2. **`data/houses.csv`** (`19,238` rows — one synthetic residential property record for every Indian PIN code, priced in INR according to its State/UT, PIN tier, and location category: `Urban`, `Semi-Urban`, `Rural`).
   - Entering a 6-digit PIN code automatically selects **State/UT**, **PIN Tier**, and **Location Category (`Urban`, `Semi-Urban`, or `Rural`)**.

> **Note:** Real estate prices are synthetic INR estimates modeled from regional and PIN-tier real estate profiles for educational/demo use—not live property transaction prices.

## Project Structure
```text
ai_activity/
├── data/
│   ├── india_pincodes.csv            # Master 19,238 Indian PIN-code tier & benchmark CSV
│   └── houses.csv                    # 19,238-row training dataset (every Indian PIN code)
├── frontend/
│   ├── index.html                    # Dashboard UI, place/PIN search & state selector
│   ├── styles.css                    # Responsive layout & animations
│   └── app.js                        # Autocomplete search, PIN lookup, INR charts
├── models/
│   └── house_price_pipeline.joblib   # Saved trained Pipeline
├── src/
│   ├── __init__.py
│   ├── market_config.py              # 36 States/UTs, PIN tiers & INR pricing formulas
│   ├── build_pincode_dataset.py      # Builds data/india_pincodes.csv from GeoNames IN.txt
│   ├── pincode_resolver.py           # Full 19,238-PIN lookup, search & prefix fallback
│   ├── api.py                        # FastAPI APIRouter & endpoints (/api/pincodes/search, /api/predict)
│   ├── generate_dataset.py           # Generates data/houses.csv across all PIN codes
│   ├── eda.py                        # Exploratory data analysis
│   ├── preprocessing.py              # Feature split & ColumnTransformer
│   ├── split_data.py                 # 80/20 state-stratified train-test split
│   ├── model.py                      # Pipeline + LinearRegression training
│   ├── evaluate.py                   # MAE, RMSE, R2 & coefficients (INR)
│   ├── persistence.py                # Save & verify joblib pipeline
│   └── predict.py                    # Interactive & CLI PIN-code predictor (INR)
├── tests/
│   ├── __init__.py
│   └── test_house_price_system.py    # Automated test suite
├── main.py                         # Root FastAPI entrypoint (Vercel & Uvicorn)
├── requirements.txt
└── README.md
```

## Running the Interactive Web Dashboard

### 1. Start the Backend Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

### 2. Open the Frontend in Your Browser
Open http://127.0.0.1:8000 in your browser.

---

## Running the CLI & Pipeline Scripts
```powershell
# Interactive CLI predictor
.\.venv\Scripts\python.exe -m src.predict

# Single-command prediction by any Indian PIN code
.\.venv\Scripts\python.exe -m src.predict --area 2000 --bedrooms 3 --bathrooms 2 --pincode 400050

# Regenerate data/houses.csv across all 19,238 PIN codes, retrain & evaluate
.\.venv\Scripts\python.exe -m src.generate_dataset
.\.venv\Scripts\python.exe -m src.persistence
.\.venv\Scripts\python.exe -m src.evaluate

# Run the automated test suite
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

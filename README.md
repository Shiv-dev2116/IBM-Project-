# Indian Urban House Price Prediction System

An end-to-end Machine Learning and interactive Streamlit web application that predicts residential property prices in **Indian Rupees (INR Lakhs)** across major Indian cities using real housing data.

---

## Project Highlights

- **Real Dataset Pipeline:** Automatically reads `dataset/train.csv` and `dataset/test.csv` (and generates a reproducible 80/20 city-stratified split from `dataset/house_price_prediction_india.csv` if `train.csv`/`test.csv` are not present).
- **Data Cleaning & Validation:** Handles missing values via median/mode imputation, removes duplicates, strips whitespace, and enforces logical real-estate bounds (`Carpet_Area_SqFt <= Super_Area_SqFt`, `Floor_Number <= Total_Floors`).
- **Exploratory Data Analysis (EDA):** Visualizes house price distributions by **City**, **Property Type**, **Area (Sq.Ft.)**, **BHK**, and numerical feature correlations.
- **Feature Engineering:** Converts categorical columns (`City`, `Locality_Type`, `Property_Type`, `Furnishing_Status`) using `OneHotEncoder` and scales numerical features using `StandardScaler` inside a unified Scikit-learn `ColumnTransformer` pipeline.
- **Multi-Model Comparison:** Trains and evaluates **Linear Regression**, **Decision Tree Regression**, and **Random Forest Regression** using **R² Score**, **MAE**, **RMSE**, and **5-Fold Cross-Validation R²**.
- **Model Persistence:** Automatically selects the best-performing model and saves the complete preprocessing + regression pipeline using **Joblib** (`models/best_house_price_model.joblib`).
- **Interactive Streamlit Dashboard:** Provides a live price predictor, market benchmark comparison, model evaluation metrics, and interactive EDA visualizations.

---

## Dataset Schema

Source: `dataset/house_price_prediction_india.csv` (2,000 records, split into 1,600 training rows in `dataset/train.csv` and 400 test rows in `dataset/test.csv`).

| Column | Type | Description |
|---|---|---|
| `Property_ID` | Identifier | Unique property ID (excluded from model features) |
| `City` | Categorical | Ahmedabad, Bengaluru, Chennai, Delhi, Hyderabad, Jaipur, Mumbai, Pune |
| `Locality_Type` | Categorical | Affordable, Mid-Range, Premium |
| `Distance_to_Metro_km` | Numerical | Distance to nearest metro station (km) |
| `Distance_to_City_Center_km` | Numerical | Distance to city center (km) |
| `Property_Type` | Categorical | Apartment, Builder Floor, Independent House, Villa |
| `BHK` | Numerical | Number of bedrooms (1–6) |
| `Bathrooms` | Numerical | Number of bathrooms (1–6) |
| `Super_Area_SqFt` | Numerical | Super built-up area in square feet |
| `Carpet_Area_SqFt` | Numerical | Carpet area in square feet |
| `Floor_Number` | Numerical | Floor on which the property is located |
| `Total_Floors` | Numerical | Total floors in the building |
| `Age_of_Property` | Numerical | Age of property in years |
| `Furnishing_Status` | Categorical | Furnished, Semi-Furnished, Unfurnished |
| `Parking` | Numerical | Number of parking spaces (0–2) |
| `Lift_Available` | Binary | `1` = Yes, `0` = No |
| `Gated_Community` | Binary | `1` = Yes, `0` = No |
| `Price_INR_Lakhs` | **Target** | Property price in Indian Rupees (Lakhs) |

---

## Project Structure

```text
IBM Project/
├── dataset/
│   ├── house_price_prediction_india.csv
│   ├── train.csv
│   └── test.csv
├── models/
│   ├── best_house_price_model.joblib
│   └── model_metadata.json
├── outputs/
│   ├── cleaning_report.json
│   ├── model_comparison.csv
│   └── plots/
│       ├── actual_vs_predicted.png
│       ├── correlation_heatmap.png
│       ├── feature_importance.png
│       ├── model_comparison.png
│       ├── price_by_bhk.png
│       ├── price_by_city.png
│       ├── price_by_property_type.png
│       ├── price_distribution.png
│       └── price_vs_area.png
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_pipeline.py
│   ├── eda.py
│   ├── predictor.py
│   └── train.py
├── tests/
│   └── test_pipeline.py
├── app.py
├── run_training.py
├── requirements.txt
└── README.md
```

---

## Model Evaluation Summary (Test Set: 400 Properties)

| Model | R² Score | MAE (₹ Lakhs) | RMSE (₹ Lakhs) | 5-Fold CV R² |
|---|---:|---:|---:|---:|
| **Random Forest Regression** | **0.9393** | **11.34** | **14.67** | **0.9297** |
| Linear Regression | 0.8918 | 14.71 | 19.59 | 0.8893 |
| Decision Tree Regression | 0.8651 | 16.27 | 21.87 | 0.8653 |

**Selected Best Model:** `Random Forest Regression`

---

## How to Run Locally

### 1. Create and Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run Data Cleaning, EDA, and Model Training

```bash
python run_training.py
```

This will:
- Read `dataset/train.csv` and `dataset/test.csv` (creating them from `dataset/house_price_prediction_india.csv` if absent)
- Clean the data and write `outputs/cleaning_report.json`
- Generate all EDA & model comparison plots under `outputs/plots/`
- Train and evaluate Linear Regression, Decision Tree Regression, and Random Forest Regression
- Save the best model to `models/best_house_price_model.joblib` and metadata to `models/model_metadata.json`

### 4. Launch the Interactive Streamlit Web App

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`) in your browser.

### 5. Run Automated Verification Tests

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```
*(Or using `pytest` if installed.)*

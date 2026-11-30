"""Shared constants, feature definitions, and file paths for StockWise AI."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.getenv("STOCKWISE_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

FORECASTS_CSV = DATA_DIR / "forecasts.csv"
EDA_JSON = DATA_DIR / "eda.json"
MODEL_BUNDLE_PATH = ARTIFACTS_DIR / "ts_model.joblib"
VAL_SHAP_PARQUET = ARTIFACTS_DIR / "val_features_and_shap.parquet"
MODEL_METADATA_JSON = ARTIFACTS_DIR / "model_metadata.json"

VAL_START = "2017-07-31"

GROCERY_FAMILIES = [
    "BEVERAGES",
    "BREAD/BAKERY",
    "CLEANING",
    "DAIRY",
    "DELI",
    "EGGS",
    "FROZEN FOODS",
    "GROCERY I",
    "GROCERY II",
    "MEATS",
    "PERSONAL CARE",
    "POULTRY",
    "PREPARED FOODS",
    "PRODUCE",
]

TS_FEATURE_COLS = [
    "store_nbr",
    "family",
    "onpromotion",
    "any_holiday",
    "dow",
    "month",
    "dom",
    "sales_lag_16",
    "sales_lag_17",
    "sales_lag_21",
    "sales_lag_28",
    "sales_lag_35",
    "sales_roll_mean_7",
    "sales_roll_mean_28",
    "sales_roll_std_7",
    "promo_lag_1",
    "promo_lead_1",
    "promo_roll_7",
    "is_weekend",
    "is_payday_15",
    "is_month_end",
    "is_payday",
]

FEATURE_LABELS: dict[str, str] = {
    "store_nbr": "Store identity",
    "family": "Product family",
    "onpromotion": "Items on promotion today",
    "any_holiday": "Holiday / event day",
    "dow": "Day of week",
    "month": "Calendar month",
    "dom": "Day of month",
    "sales_lag_16": "Sales 16 days ago",
    "sales_lag_17": "Sales 17 days ago",
    "sales_lag_21": "Same weekday 3 weeks ago",
    "sales_lag_28": "Same weekday 4 weeks ago",
    "sales_lag_35": "Same weekday 5 weeks ago",
    "sales_roll_mean_7": "7-day rolling avg (lagged 16d)",
    "sales_roll_mean_28": "28-day rolling avg (lagged 16d)",
    "sales_roll_std_7": "7-day sales volatility (lagged 16d)",
    "promo_lag_1": "Items on promo yesterday",
    "promo_lead_1": "Items on promo tomorrow",
    "promo_roll_7": "7-day promo intensity",
    "is_weekend": "Weekend indicator",
    "is_payday_15": "Mid-month payday (15th)",
    "is_month_end": "Month-end payday",
    "is_payday": "Any Ecuador payday (15th/month-end)",
}

FEATURE_GROUPS: dict[str, str] = {
    "store_nbr": "Store & Category",
    "family": "Store & Category",
    "onpromotion": "Promotions",
    "promo_lag_1": "Promotions",
    "promo_lead_1": "Promotions",
    "promo_roll_7": "Promotions",
    "any_holiday": "Calendar & Events",
    "dow": "Calendar & Events",
    "month": "Calendar & Events",
    "dom": "Calendar & Events",
    "is_weekend": "Calendar & Events",
    "is_payday_15": "Calendar & Events",
    "is_month_end": "Calendar & Events",
    "is_payday": "Calendar & Events",
    "sales_lag_16": "Recent Sales History",
    "sales_lag_17": "Recent Sales History",
    "sales_lag_21": "Recent Sales History",
    "sales_lag_28": "Recent Sales History",
    "sales_lag_35": "Recent Sales History",
    "sales_roll_mean_7": "Recent Sales History",
    "sales_roll_mean_28": "Recent Sales History",
    "sales_roll_std_7": "Recent Sales History",
}

SERVICE_LEVELS: dict[str, float] = {
    "80%": 0.84,
    "90%": 1.28,
    "95%": 1.64,
    "99%": 2.33,
}

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

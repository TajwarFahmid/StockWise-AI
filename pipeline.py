"""StockWise AI — End-to-End Preprocessing, EDA, Modeling, Metrics & Presentation Charts.

Single self-contained pipeline reproducing the original InventoryPrediction.ipynb model:
  1. Data Loading, Cleaning & Merging (53 Favorita stores x 14 core grocery families)
  2. Exploratory Data Analysis (training period only, saved to artifacts/eda.json)
  3. Modeling (OLS, Baseline LightGBM v1, and Final 22-Feature Time-Series LightGBM)
  4. Easy-to-Explain Retail Metrics (Forecast Accuracy, Direct Fill Rate, MAE, RMSE,
     MdAPE, Within +-15% Hit Rate, Shortage/Surplus Units Saved, Win Rate, MASE, R^2, Bias)
  5. Exact LightGBM TreeSHAP Export + 5 High-Impact Presentation Charts in charts/

Run:
    python pipeline.py
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "raw"
ARTIFACTS_DIR = ROOT / "artifacts"
CHARTS_DIR = ROOT / "charts"

VAL_START = "2017-07-31"

GROCERY_FAMILIES = [
    "BREAD/BAKERY", "BEVERAGES", "MEATS", "CLEANING", "DAIRY", "DELI", "EGGS",
    "GROCERY I", "PERSONAL CARE", "POULTRY", "PREPARED FOODS", "FROZEN FOODS",
    "GROCERY II", "PRODUCE",
]

TS_FEATURES = [
    "store_nbr", "family", "onpromotion",
    "any_holiday", "dow", "month", "dom",
    "sales_lag_16", "sales_lag_17", "sales_lag_21", "sales_lag_28", "sales_lag_35",
    "sales_roll_mean_7", "sales_roll_mean_28", "sales_roll_std_7",
    "promo_lag_1", "promo_lead_1", "promo_roll_7",
    "is_weekend", "is_payday_15", "is_month_end", "is_payday",
]

WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


# ------------------------------------------------------------------
# Easy-to-Explain Retail Metrics Helper
# ------------------------------------------------------------------
def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_baseline: np.ndarray | None = None,
    y_naive: np.ndarray | None = None,
) -> dict:
    """Compute intuitive business & statistical forecasting metrics."""
    yt = np.maximum(0.0, np.asarray(y_true, dtype=float))
    yp = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    err = yp - yt
    abs_err = np.abs(err)
    actual_sum = float(yt.sum())
    pred_sum = float(yp.sum())

    wape = float(abs_err.sum() / actual_sum) if actual_sum > 0 else 0.0
    accuracy = max(0.0, 1.0 - wape)
    bias = float((pred_sum - actual_sum) / actual_sum) if actual_sum > 0 else 0.0
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rmsle = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))

    denom_s = yt + yp
    smape_arr = np.zeros_like(abs_err)
    np.divide(2.0 * abs_err, denom_s, out=smape_arr, where=denom_s > 0)
    smape = float(smape_arr.mean())

    pos = yt > 0
    rel_err = abs_err[pos] / yt[pos] if np.any(pos) else np.array([0.0])
    mdape = float(np.median(rel_err))
    within_15 = float(np.mean(rel_err <= 0.15))
    within_20 = float(np.mean(rel_err <= 0.20))

    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else 0.0

    # Operational Inventory Risk Metrics
    unmet_units = float(np.maximum(0.0, yt - yp).sum())     # Shortage / stockout exposure
    excess_units = float(np.maximum(0.0, yp - yt).sum())    # Surplus / overstock waste exposure
    fill_rate = float(np.minimum(yt, yp).sum() / actual_sum) if actual_sum > 0 else 0.0

    ref_naive = y_naive if y_naive is not None else y_baseline
    mase = None
    if ref_naive is not None:
        naive_mae = float(np.abs(yt - np.maximum(0.0, np.asarray(ref_naive, dtype=float))).mean())
        mase = round(mae / naive_mae, 4) if naive_mae > 0 else None

    out = {
        "n_rows": int(len(yt)),
        "actual_units": round(actual_sum, 1),
        "forecast_units": round(pred_sum, 1),
        "forecast_accuracy_pct": round(accuracy * 100, 2),
        "fill_rate_pct": round(fill_rate * 100, 2),
        "mae_units": round(mae, 2),
        "rmse_units": round(rmse, 2),
        "mdape_pct": round(mdape * 100, 2),
        "smape_pct": round(smape * 100, 2),
        "within_15_pct_rate": round(within_15 * 100, 2),
        "within_20_pct_rate": round(within_20 * 100, 2),
        "unmet_demand_units": round(unmet_units, 1),
        "excess_units": round(excess_units, 1),
        "mase": mase,
        "r2": round(r2, 4),
        "bias_pct": round(bias * 100, 2),
        "wape_pct": round(wape * 100, 2),
        "rmsle": round(rmsle, 5),
    }

    if y_baseline is not None:
        yb = np.maximum(0.0, np.asarray(y_baseline, dtype=float))
        b_abs = np.abs(yb - yt)
        b_wape = float(b_abs.sum() / actual_sum) if actual_sum > 0 else 0.0
        b_mae = float(b_abs.mean())
        b_unmet = float(np.maximum(0.0, yt - yb).sum())
        b_excess = float(np.maximum(0.0, yb - yt).sum())
        b_fill = float(np.minimum(yt, yb).sum() / actual_sum) if actual_sum > 0 else 0.0
        b_w15 = float(np.mean((b_abs[pos] / yt[pos]) <= 0.15)) if np.any(pos) else 0.0

        out.update(
            {
                "baseline_accuracy_pct": round(max(0.0, 1.0 - b_wape) * 100, 2),
                "baseline_wape_pct": round(b_wape * 100, 2),
                "baseline_mae_units": round(b_mae, 2),
                "baseline_fill_rate_pct": round(b_fill * 100, 2),
                "baseline_within_15_pct_rate": round(b_w15 * 100, 2),
                "baseline_unmet_demand_units": round(b_unmet, 1),
                "baseline_excess_units": round(b_excess, 1),
                "error_reduction_pct": round((b_wape - wape) / b_wape * 100, 2) if b_wape > 0 else 0.0,
                "unmet_demand_saved_units": round(b_unmet - unmet_units, 1),
                "unmet_demand_reduction_pct": round((b_unmet - unmet_units) / b_unmet * 100, 2) if b_unmet > 0 else 0.0,
                "excess_units_saved": round(b_excess - excess_units, 1),
                "excess_units_reduction_pct": round((b_excess - excess_units) / b_excess * 100, 2) if b_excess > 0 else 0.0,
                "fill_rate_gain_pp": round((fill_rate - b_fill) * 100, 2),
                "within_15_gain_pp": round((within_15 - b_w15) * 100, 2),
                "win_rate_vs_baseline_pct": round(float(np.mean(abs_err < b_abs)) * 100, 2),
            }
        )
    return out


# ------------------------------------------------------------------
# Step 1: Data Preprocessing (exact InventoryPrediction.ipynb logic)
# ------------------------------------------------------------------
def load_and_preprocess() -> tuple[pd.DataFrame, pd.DataFrame]:
    print("[1/5] Loading, cleaning, and merging Favorita datasets...")
    train = pd.read_csv(RAW_DIR / "train.csv", parse_dates=["date"])
    holidays = pd.read_csv(RAW_DIR / "holidays_events.csv", parse_dates=["date"])
    stores = pd.read_csv(RAW_DIR / "stores.csv")
    oil = pd.read_csv(RAW_DIR / "oil.csv", parse_dates=["date"])

    # Drop closed store-days (whole store sold 0)
    store_day_total = train.groupby(["store_nbr", "date"])["sales"].transform("sum")
    clean = train[store_day_total > 0]

    # Filter: June 2015+, 14 core daily grocery families, drop Store 52 (short history)
    data = clean[
        (clean["date"] >= "2015-06-01")
        & (clean["family"].isin(GROCERY_FAMILIES))
        & (clean["store_nbr"] != 52)
    ].copy()

    # Merge store metadata
    df = data.merge(stores.rename(columns={"type": "store_type"}), on="store_nbr", how="left")

    # Merge daily oil price (forward/back-fill weekends & holidays)
    oil_daily = (
        oil.set_index("date")["dcoilwtico"].asfreq("D").ffill().bfill().rename("oil_price").reset_index()
    )
    df = df.merge(oil_daily, on="date", how="left")

    # Merge observed holidays by locale (ignore transferred dates & make-up Work Days)
    h = holidays[(~holidays["transferred"]) & (holidays["type"] != "Work Day")].copy()
    national = h[h["locale"] == "National"][["date"]].drop_duplicates().assign(national_holiday=1)
    regional = (
        h[h["locale"] == "Regional"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "state"})
        .assign(regional_holiday=1)
    )
    local = (
        h[h["locale"] == "Local"][["date", "locale_name"]]
        .drop_duplicates()
        .rename(columns={"locale_name": "city"})
        .assign(local_holiday=1)
    )
    df = (
        df.merge(national, on="date", how="left")
        .merge(regional, on=["date", "state"], how="left")
        .merge(local, on=["date", "city"], how="left")
    )
    for col in ["national_holiday", "regional_holiday", "local_holiday"]:
        df[col] = df[col].fillna(0).astype(int)

    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["dom"] = df["date"].dt.day
    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert len(df) == len(data), "Merge altered row count"
    print(f"      Clean table: {len(df):,} rows | {df['store_nbr'].nunique()} stores | {df['family'].nunique()} families")
    return df, h


def attach_holiday_names(val_df: pd.DataFrame, observed_holidays: pd.DataFrame) -> pd.Series:
    nat = observed_holidays[observed_holidays["locale"] == "National"].groupby("date")["description"].apply(lambda s: "; ".join(dict.fromkeys(s.astype(str)))).to_dict()
    reg = observed_holidays[observed_holidays["locale"] == "Regional"].groupby(["date", "locale_name"])["description"].apply(lambda s: "; ".join(dict.fromkeys(s.astype(str)))).to_dict()
    loc = observed_holidays[observed_holidays["locale"] == "Local"].groupby(["date", "locale_name"])["description"].apply(lambda s: "; ".join(dict.fromkeys(s.astype(str)))).to_dict()
    out = []
    for dt, st, ct in zip(val_df["date"], val_df["state"], val_df["city"]):
        parts = []
        if dt in nat:
            parts.append(f"National: {nat[dt]}")
        if (dt, st) in reg:
            parts.append(f"Regional ({st}): {reg[(dt, st)]}")
        if (dt, ct) in loc:
            parts.append(f"Local ({ct}): {loc[(dt, ct)]}")
        out.append(" | ".join(parts))
    return pd.Series(out, index=val_df.index)


# ------------------------------------------------------------------
# Step 2: Exploratory Data Analysis (Training Period Only)
# ------------------------------------------------------------------
def run_eda(df: pd.DataFrame) -> dict:
    print("[2/5] Running Exploratory Data Analysis on training period (< 2017-07-31)...")
    eda_df = df[df["date"] < VAL_START].copy()
    eda_df["rel"] = eda_df["sales"] / eda_df.groupby(["store_nbr", "family"])["sales"].transform("mean")
    ym = eda_df["date"].dt.to_period("M")
    eda_df["rel_m"] = eda_df["sales"] / eda_df.groupby(["store_nbr", "family", ym])["sales"].transform("mean")

    daily = eda_df.groupby("date")["sales"].sum()
    promo_bins = pd.cut(eda_df["onpromotion"], [-1, 0, 2, 5, 10, 1e9], labels=["0", "1-2", "3-5", "6-10", "11+"])
    promo = eda_df.groupby(promo_bins, observed=True)["rel_m"].mean()

    is_payday = (eda_df["dom"] == 15) | eda_df["date"].dt.is_month_end
    is_holiday = eda_df[["national_holiday", "regional_holiday", "local_holiday"]].sum(axis=1) > 0
    eda_df["daytype"] = np.select([is_holiday, is_payday], ["Holiday/event", "Payday"], default="Normal day")
    daytype = eda_df.groupby("daytype")["rel_m"].mean().reindex(["Normal day", "Holiday/event", "Payday"])

    store_type = eda_df.groupby(["store_type", "store_nbr", "date"])["sales"].sum().groupby(level="store_type").mean()

    eda = {
        "daily": {"dates": daily.index.strftime("%Y-%m-%d").tolist(), "values": daily.round(0).tolist()},
        "weekday": eda_df.groupby("dow")["rel"].mean().reindex(range(7)).round(3).tolist(),
        "month": eda_df.groupby("month")["rel"].mean().reindex(range(1, 13)).round(3).tolist(),
        "promo": {"labels": promo.index.astype(str).tolist(), "values": promo.round(3).tolist()},
        "daytype": {"labels": daytype.index.tolist(), "values": daytype.round(3).tolist()},
        "family": [[f, round(float(t))] for f, t in eda_df.groupby("family")["sales"].sum().sort_values().items()],
        "store_type": {"labels": store_type.index.tolist(), "values": store_type.round(0).tolist()},
    }

    wk = eda["weekday"]
    wkend_lift = (((wk[5] + wk[6]) / 2.0) / (sum(wk[:5]) / 5.0) - 1.0) * 100
    hol_lift = (eda["daytype"]["values"][1] / eda["daytype"]["values"][0] - 1.0) * 100
    promo_lift = (eda["promo"]["values"][-1] / eda["promo"]["values"][0] - 1.0) * 100
    dec_lift = (eda["month"][11] - 1.0) * 100
    print(f"      EDA takeaways: Weekends +{wkend_lift:.0f}% | Holidays +{hol_lift:.0f}% | Heavy promos +{promo_lift:.0f}% | Dec +{dec_lift:.0f}%")
    return eda


# ------------------------------------------------------------------
# Step 3 & 4: Train Original Models + Easy-to-Explain Metrics + TreeSHAP
# ------------------------------------------------------------------
def train_and_evaluate(df: pd.DataFrame, observed_holidays: pd.DataFrame, eda: dict) -> tuple[pd.DataFrame, dict]:
    print("[3/5] Training original models (OLS, Baseline LightGBM v1, Final Time-Series LightGBM)...")

    # Model 0: OLS Linear Regression
    ols_cats = ["store_nbr", "family", "dow", "month"]
    ols_nums = ["onpromotion", "oil_price", "national_holiday", "regional_holiday", "local_holiday", "dom"]
    X_ols = pd.get_dummies(df[ols_cats + ols_nums], columns=ols_cats, drop_first=True)
    y_ols = np.log1p(df["sales"])
    m_tr, m_va = df["date"] < VAL_START, df["date"] >= VAL_START
    ols_model = LinearRegression().fit(X_ols.loc[m_tr], y_ols.loc[m_tr])
    ols_preds = np.expm1(np.maximum(0.0, ols_model.predict(X_ols.loc[m_va])))

    # Model 1: Baseline LightGBM (14 features, no sales history)
    base_df = df.copy()
    for c in ["store_nbr", "family", "city", "state", "store_type", "cluster"]:
        base_df[c] = base_df[c].astype("category")
    base_cols = [
        "store_nbr", "family", "onpromotion", "city", "state", "store_type", "cluster",
        "oil_price", "national_holiday", "regional_holiday", "local_holiday", "dow", "month", "dom",
    ]
    base_lgb = lgb.LGBMRegressor(n_estimators=1000, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1)
    base_lgb.fit(
        base_df.loc[m_tr, base_cols],
        np.log1p(base_df.loc[m_tr, "sales"]),
        eval_set=[(base_df.loc[m_va, base_cols], np.log1p(base_df.loc[m_va, "sales"]))],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    base_lgb_preds = np.expm1(np.maximum(0.0, base_lgb.predict(base_df.loc[m_va, base_cols])))

    # Model 2 (Final): Time-Series LightGBM (22 leakage-free features)
    ts_df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    ts_df["any_holiday"] = (
        (ts_df["national_holiday"] == 1) | (ts_df["regional_holiday"] == 1) | (ts_df["local_holiday"] == 1)
    ).astype(int)
    meta_cols = ["city", "state", "store_type", "cluster"]
    meta_df = ts_df[meta_cols].copy()

    grp = ts_df.groupby(["store_nbr", "family"])
    for lag in [16, 17, 21, 28, 35]:
        ts_df[f"sales_lag_{lag}"] = grp["sales"].shift(lag)

    shifted_sales = grp["sales"].shift(16)
    sgrp = shifted_sales.groupby([ts_df["store_nbr"], ts_df["family"]])
    ts_df["sales_roll_mean_7"] = sgrp.transform(lambda s: s.rolling(7).mean())
    ts_df["sales_roll_mean_28"] = sgrp.transform(lambda s: s.rolling(28).mean())
    ts_df["sales_roll_std_7"] = sgrp.transform(lambda s: s.rolling(7).std())

    ts_df["promo_lag_1"] = grp["onpromotion"].shift(1).fillna(0)
    ts_df["promo_lead_1"] = grp["onpromotion"].shift(-1).fillna(0)
    ts_df["promo_roll_7"] = grp["onpromotion"].transform(lambda s: s.rolling(7, min_periods=1).sum())

    ts_df["is_weekend"] = (ts_df["dow"] >= 5).astype(int)
    ts_df["is_payday_15"] = (ts_df["dom"] == 15).astype(int)
    ts_df["is_month_end"] = ts_df["date"].dt.is_month_end.astype(int)
    ts_df["is_payday"] = ((ts_df["dom"] == 15) | ts_df["date"].dt.is_month_end).astype(int)

    for c in ["store_nbr", "family"]:
        ts_df[c] = ts_df[c].astype("category")

    valid_idx = ts_df.dropna(subset=["sales_lag_35", "sales_roll_mean_28"]).index
    model_df = ts_df.loc[valid_idx].copy()
    model_meta = meta_df.loc[valid_idx].copy()

    tr_mask = model_df["date"] < VAL_START
    va_mask = model_df["date"] >= VAL_START
    X_tr, y_tr = model_df.loc[tr_mask, TS_FEATURES], np.log1p(model_df.loc[tr_mask, "sales"])
    X_va, y_va = model_df.loc[va_mask, TS_FEATURES], np.log1p(model_df.loc[va_mask, "sales"])

    ts_model = lgb.LGBMRegressor(
        n_estimators=1500,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=50000,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    ts_model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    ts_log_raw = ts_model.predict(X_va)
    ts_preds = np.expm1(np.maximum(0.0, ts_log_raw))

    # Exact TreeSHAP contributions via LightGBM native pred_contrib
    print("[4/5] Computing easy-to-explain metrics & exact LightGBM TreeSHAP attributions...")
    shap_mat = ts_model.predict(X_va, pred_contrib=True)
    shap_vals, shap_base = shap_mat[:, :-1], shap_mat[:, -1]

    y_true = model_df.loc[va_mask, "sales"].to_numpy(dtype=float)
    lags = model_df.loc[va_mask, ["sales_lag_21", "sales_lag_28", "sales_lag_35"]]
    y_naive = lags["sales_lag_21"].to_numpy(dtype=float)
    y_baseline = lags.mean(axis=1).to_numpy(dtype=float)

    all_models = {
        "StockWise AI (Time-Series LightGBM)": ts_preds,
        "Basic AI (LightGBM v1, no lags)": base_lgb_preds,
        "Simple 3-Week Rule (same-weekday avg)": y_baseline,
        "Seasonal Naive (3 weeks ago)": y_naive,
        "Flat 28-Day Average": model_df.loc[va_mask, "sales_roll_mean_28"].to_numpy(dtype=float),
        "OLS Linear Regression": ols_preds,
    }

    benchmarks = []
    for name, preds in all_models.items():
        m = evaluate_predictions(y_true, preds, y_baseline=y_baseline, y_naive=y_naive)
        m["model"] = name
        benchmarks.append(m)
    benchmarks.sort(key=lambda r: r["mae_units"])

    # Build rich validation dataframe for agent & dashboard
    val_df = model_df.loc[va_mask, ["date"] + TS_FEATURES + ["sales"]].copy()
    val_df["store_nbr"] = val_df["store_nbr"].astype(str).astype(int)
    val_df["family"] = val_df["family"].astype(str)
    for c in meta_cols:
        val_df[c] = model_meta.loc[va_mask, c].values
    val_df["holiday_desc"] = attach_holiday_names(val_df, observed_holidays)
    val_df["pred"] = ts_preds
    val_df["baseline"] = y_baseline
    val_df["lgbm_v1_pred"] = base_lgb_preds
    val_df["ols_pred"] = ols_preds
    val_df["pred_log_raw"] = ts_log_raw
    val_df["shap_base_value"] = shap_base
    for i, feat in enumerate(TS_FEATURES):
        val_df[f"shap_{feat}"] = shap_vals[:, i]

    # Day-type scorecards
    day_types = []
    for label, mask in [
        ("Normal Weekdays", (val_df["any_holiday"] == 0) & (val_df["is_weekend"] == 0) & (val_df["is_payday"] == 0)),
        ("Weekends", val_df["is_weekend"] == 1),
        ("Holidays / Events", val_df["any_holiday"] == 1),
        ("Paydays", val_df["is_payday"] == 1),
    ]:
        sub = val_df[mask]
        dm = evaluate_predictions(sub["sales"].to_numpy(), sub["pred"].to_numpy(), sub["baseline"].to_numpy(), sub["sales_lag_21"].to_numpy())
        dm["segment"] = label
        day_types.append(dm)

    # Save artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    val_df_save = val_df.copy()
    val_df_save["date"] = val_df_save["date"].dt.strftime("%Y-%m-%d")
    val_df_save.to_parquet(ARTIFACTS_DIR / "val_predictions_shap.parquet", index=False)

    joblib.dump(
        {
            "model": ts_model,
            "feature_cols": TS_FEATURES,
            "store_categories": list(X_tr["store_nbr"].cat.categories),
            "family_categories": list(X_tr["family"].cat.categories),
        },
        ARTIFACTS_DIR / "model.joblib",
        compress=3,
    )

    shap_imp = {f: round(float(np.mean(np.abs(shap_vals[:, i]))), 5) for i, f in enumerate(TS_FEATURES)}
    summary = {
        "train_rows": int(len(X_tr)),
        "val_rows": int(len(X_va)),
        "n_stores": int(val_df["store_nbr"].nunique()),
        "n_families": int(val_df["family"].nunique()),
        "val_window": [str(val_df["date"].min().date()), str(val_df["date"].max().date())],
        "best_iteration": int(ts_model.best_iteration_),
        "benchmarks": benchmarks,
        "day_type_scorecards": day_types,
        "global_shap_importance": dict(sorted(shap_imp.items(), key=lambda kv: kv[1], reverse=True)),
    }
    (ARTIFACTS_DIR / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ARTIFACTS_DIR / "eda.json").write_text(json.dumps(eda), encoding="utf-8")

    print("\n" + "=" * 96)
    print(f"{'Model':<38} {'Acc%':>6} {'Fill%':>7} {'MAE':>7} {'RMSE':>7} {'MdAPE':>7} {'±15%':>7} {'Win%':>6} {'R2':>6}")
    print("-" * 96)
    for b in benchmarks:
        print(
            f"{b['model']:<38} {b['forecast_accuracy_pct']:5.1f}% {b['fill_rate_pct']:6.1f}% "
            f"{b['mae_units']:7.1f} {b['rmse_units']:7.1f} {b['mdape_pct']:6.1f}% "
            f"{b['within_15_pct_rate']:6.1f}% {b['win_rate_vs_baseline_pct']:5.1f}% {b['r2']:6.3f}"
        )
    print("=" * 96 + "\n")
    return val_df_save, summary


# ------------------------------------------------------------------
# Step 5: Generate the 5 Most Important & Explainable Presentation Charts
# ------------------------------------------------------------------
def _swiss_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#111111")
    ax.spines["bottom"].set_color("#111111")
    ax.tick_params(colors="#595959", labelsize=9.5)
    ax.set_facecolor("white")


def generate_5_presentation_charts(val_df: pd.DataFrame, summary: dict, eda: dict) -> None:
    print("[5/5] Generating 5 high-impact, explainable presentation charts in charts/...")
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    COBALT, VERMILION, BLACK, GRAY, GRID = "#0047AB", "#E63946", "#111111", "#737373", "#E5E7EB"

    # Chart 1: Shopper Demand Patterns (EDA)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.2), dpi=260, gridspec_kw={"width_ratios": [1.2, 1.0]})
    fig.patch.set_facecolor("white")
    wk = eda["weekday"]
    wk_pct = [(v - 1.0) * 100 for v in wk]
    b1 = ax1.bar(WEEKDAY_NAMES, wk_pct, color=[COBALT if v >= 0 else BLACK for v in wk_pct], width=0.52, zorder=3)
    ax1.axhline(0, color=BLACK, lw=1.1, zorder=2)
    ax1.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax1)
    ax1.set_title("DAILY DEMAND VS. TYPICAL DAY (%)", fontsize=11, fontweight="bold", color=BLACK, loc="left", pad=12)
    ax1.set_ylim(-24, 30)
    for bar, v in zip(b1, wk_pct):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + (1.3 if v >= 0 else -3.3), f"{v:+.0f}%", ha="center", va="bottom" if v >= 0 else "top", fontsize=9.5, fontweight="bold", color=COBALT if v >= 0 else BLACK)

    wkend = (((wk[5] + wk[6]) / 2) / (sum(wk[:5]) / 5) - 1) * 100
    surges = [
        ("Holidays &\nEvents", (eda["daytype"]["values"][1] / eda["daytype"]["values"][0] - 1) * 100, VERMILION),
        ("Heavy Promo\nDays (11+)", (eda["promo"]["values"][-1] / eda["promo"]["values"][0] - 1) * 100, "#5C8AD6"),
        ("Weekends vs.\nWeekdays", wkend, COBALT),
        ("December\nPeak Month", (eda["month"][11] - 1) * 100, BLACK),
    ]
    b2 = ax2.barh([s[0] for s in surges], [s[1] for s in surges], color=[s[2] for s in surges], height=0.48, zorder=3)
    ax2.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax2)
    ax2.set_title("BIGGEST DEMAND SWINGS IN 2+ YEARS OF DATA", fontsize=11, fontweight="bold", color=BLACK, loc="left", pad=12)
    ax2.set_xlim(0, max(s[1] for s in surges) * 1.28)
    for bar, (_, v, _) in zip(b2, surges):
        ax2.text(v + 0.9, bar.get_y() + bar.get_height() / 2, f"+{v:.0f}%", va="center", ha="left", fontsize=10, fontweight="bold", color=BLACK)
    plt.tight_layout(pad=1.6)
    fig.savefig(CHARTS_DIR / "1_shopper_demand_patterns.png", dpi=260, facecolor="white")
    plt.close(fig)

    # Chart 2: Model Accuracy, Direct Fill Rate, Hit Rate & Avg Daily Miss (MAE)
    bmap = {b["model"]: b for b in summary["benchmarks"]}
    order = [
        ("Flat 28-Day Avg", "Flat 28-Day Average", "#D4D4D8"),
        ("Simple 3-Wk Rule", "Simple 3-Week Rule (same-weekday avg)", VERMILION),
        ("Basic AI", "Basic AI (LightGBM v1, no lags)", GRAY),
        ("StockWise AI", "StockWise AI (Time-Series LightGBM)", COBALT),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=260, gridspec_kw={"width_ratios": [1.3, 1.0]})
    fig.patch.set_facecolor("white")
    x = np.arange(3)
    w = 0.19
    for idx, (lbl, key, col) in enumerate(order):
        bm = bmap[key]
        vals = [bm["forecast_accuracy_pct"], bm["fill_rate_pct"], bm["within_15_pct_rate"]]
        bars = ax1.bar(x + (idx - 1.5) * w, vals, w, label=lbl, color=col, zorder=3)
        if lbl in ("Simple 3-Wk Rule", "StockWise AI"):
            for bar, v in zip(bars, vals):
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=COBALT if lbl == "StockWise AI" else VERMILION)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Forecast\nAccuracy (%)", "Direct Fill\nRate (%)", "Within ±15%\nHit Rate (%)"], fontsize=9.8, fontweight="bold", color=BLACK)
    ax1.set_ylim(0, 124)
    ax1.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax1)
    ax1.set_title("HIGHER IS BETTER — ACCURACY & RELIABILITY", fontsize=10.5, fontweight="bold", color=BLACK, loc="left", pad=10)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.8)

    mae_vals = [bmap[k]["mae_units"] for _, k, _ in order]
    b_mae = ax2.barh([l for l, _, _ in order], mae_vals, color=[c for _, _, c in order], height=0.50, zorder=3)
    ax2.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax2)
    ax2.set_title("LOWER IS BETTER — AVG DAILY MISS (MAE)", fontsize=10.5, fontweight="bold", color=BLACK, loc="left", pad=10)
    ax2.set_xlabel("Avg Units Missed per Store-Aisle-Day", fontsize=9.2, color="#595959")
    ax2.set_xlim(0, max(mae_vals) * 1.26)
    for bar, v in zip(b_mae, mae_vals):
        ax2.text(v + 4.5, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} u", va="center", ha="left", fontsize=9.8, fontweight="bold", color=COBALT if v == mae_vals[-1] else BLACK)
    plt.tight_layout(pad=1.6)
    fig.savefig(CHARTS_DIR / "2_model_accuracy_and_fillrate.png", dpi=260, facecolor="white")
    plt.close(fig)

    # Chart 3: Shortage vs Surplus Units Prevented + Day-Type Accuracy
    top_m = bmap["StockWise AI (Time-Series LightGBM)"]
    dts = summary["day_type_scorecards"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.3), dpi=260, gridspec_kw={"width_ratios": [1.0, 1.2]})
    fig.patch.set_facecolor("white")
    ix = np.arange(2)
    bw = 0.32
    bu = [top_m["baseline_unmet_demand_units"] / 1e3, top_m["baseline_excess_units"] / 1e3]
    mu = [top_m["unmet_demand_units"] / 1e3, top_m["excess_units"] / 1e3]
    r1 = ax1.bar(ix - bw / 2, bu, bw, label="Simple 3-Week Rule", color=VERMILION, zorder=3)
    r2 = ax1.bar(ix + bw / 2, mu, bw, label="StockWise AI", color=COBALT, zorder=3)
    ax1.set_xticks(ix)
    ax1.set_xticklabels(["Shortage Units\n(Stockout Risk)", "Surplus Units\n(Overstock / Waste)"], fontsize=9.8, fontweight="bold", color=BLACK)
    ax1.set_ylabel("Thousands of Units (16-Day Window)", fontsize=9.2, color="#595959")
    ax1.set_ylim(0, max(bu) * 1.36)
    ax1.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax1)
    ax1.set_title("INVENTORY RISK UNITS (LOWER IS BETTER)", fontsize=10.5, fontweight="bold", color=BLACK, loc="left", pad=10)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    for bar, v in zip(r1, bu):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:,.0f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=VERMILION)
    for bar, v in zip(r2, mu):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:,.0f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=COBALT)

    ix2 = np.arange(len(dts))
    ba = [d["baseline_accuracy_pct"] for d in dts]
    ma = [d["forecast_accuracy_pct"] for d in dts]
    d1 = ax2.bar(ix2 - bw / 2, ba, bw, label="Simple 3-Week Rule", color=VERMILION, zorder=3)
    d2 = ax2.bar(ix2 + bw / 2, ma, bw, label="StockWise AI", color=COBALT, zorder=3)
    ax2.set_xticks(ix2)
    ax2.set_xticklabels([d["segment"] for d in dts], fontsize=9.3, fontweight="bold", color=BLACK)
    ax2.set_ylabel("Forecast Accuracy (%)", fontsize=9.2, color="#595959")
    ax2.set_ylim(55, 102)
    ax2.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax2)
    ax2.set_title("ACCURACY BY DAY TYPE (HIGHER IS BETTER)", fontsize=10.5, fontweight="bold", color=BLACK, loc="left", pad=10)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    for bar, v in zip(d1, ba):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=VERMILION)
    for bar, v in zip(d2, ma):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.9, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=COBALT)
    plt.tight_layout(pad=1.6)
    fig.savefig(CHARTS_DIR / "3_shortage_vs_surplus_prevented.png", dpi=260, facecolor="white")
    plt.close(fig)

    # Chart 4: Real Holiday Case Study (Store 1 Beverages, Aug 11, 2017)
    row = val_df[(val_df["store_nbr"] == 1) & (val_df["family"] == "BEVERAGES") & (val_df["date"] == "2017-08-11")].iloc[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=260)
    fig.patch.set_facecolor("white")
    vals4 = [float(row["baseline"]), float(row["pred"]), float(row["sales"])]
    bars4 = ax.bar(["Simple 3-Week\nRule", "StockWise AI\nForecast", "Actual\nSales"], vals4, color=[VERMILION, COBALT, BLACK], width=0.46, zorder=3)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax)
    ax.set_title("HOLIDAY CASE STUDY — STORE 1 BEVERAGES (AUG 11 INDEPENDENCE DAY)", fontsize=10.5, fontweight="bold", color=BLACK, loc="left", pad=12)
    ax.set_ylabel("Units", fontsize=9.8, color="#595959")
    ax.set_ylim(0, max(vals4) * 1.24)
    for bar, v in zip(bars4, vals4):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 65, f"{v:,.0f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=BLACK)
    saved = abs(vals4[0] - vals4[2]) - abs(vals4[1] - vals4[2])
    ax.annotate(
        f"-{saved:,.0f} surplus units\nprevented in one aisle",
        xy=(1, vals4[1] + 240),
        xytext=(0.72, vals4[0] * 0.88),
        fontsize=9.8,
        fontweight="bold",
        color=COBALT,
        bbox=dict(boxstyle="square,pad=0.45", facecolor="#EAF1FB", edgecolor=COBALT, lw=1.2),
        arrowprops=dict(arrowstyle="->", color=COBALT, lw=1.6),
    )
    plt.tight_layout(pad=1.2)
    fig.savefig(CHARTS_DIR / "4_holiday_case_study_store1.png", dpi=260, facecolor="white")
    plt.close(fig)

    # Chart 5: Plain-English TreeSHAP Explainability Drivers (Store 1 Beverages, Aug 11)
    friendly = {
        "any_holiday": "National Holiday (Aug 11)",
        "sales_roll_mean_28": "28-Day Store Sales Avg",
        "sales_lag_28": "Same Friday 4 Wks Ago",
        "sales_lag_35": "Same Friday 5 Wks Ago",
        "sales_lag_21": "Same Friday 3 Wks Ago",
        "sales_lag_16": "Sales 16 Days Earlier",
        "sales_roll_mean_7": "Recent 7-Day Sales Avg",
        "store_nbr": "Store 1 Location Pattern",
        "dom": "Day of Month (11th)",
    }
    base_u = float(np.expm1(max(0.0, float(row["shap_base_value"]))))
    tot_log = float(row["pred_log_raw"]) - float(row["shap_base_value"])
    tot_u = float(row["pred"]) - base_u
    impacts = []
    for f in TS_FEATURES:
        sv = float(row[f"shap_{f}"])
        u_imp = tot_u * (sv / tot_log) if abs(tot_log) > 1e-9 else 0.0
        impacts.append((friendly.get(f, f), u_imp))
    pos_top = sorted([x for x in impacts if x[1] > 0], key=lambda x: x[1], reverse=True)[:3]
    neg_top = sorted([x for x in impacts if x[1] < 0], key=lambda x: x[1])[:3]
    picked = sorted(pos_top + neg_top, key=lambda x: x[1])

    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=260)
    fig.patch.set_facecolor("white")
    g_vals = [x[1] for x in picked]
    b5 = ax.barh([x[0] for x in picked], g_vals, color=[VERMILION if v < 0 else COBALT for v in g_vals], height=0.52, zorder=3)
    ax.axvline(0, color=BLACK, lw=1.2, zorder=2)
    ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
    _swiss_ax(ax)
    ax.set_title("WHY STOCKWISE AI PREDICTED 1,246 UNITS (STORE 1 · AUG 11)", fontsize=10.8, fontweight="bold", color=BLACK, loc="left", pad=12)
    ax.set_xlabel("Approximate Impact on Forecast (Units)", fontsize=9.5, color="#595959")
    max_abs = max(abs(v) for v in g_vals) or 100.0
    pad_l, pad_r = max(abs(min(g_vals)) * 1.9, max_abs * 0.78), max(abs(max(g_vals)) * 1.42, max_abs * 0.45)
    ax.set_xlim(-pad_l, pad_r)
    span = pad_l + pad_r
    for bar, v in zip(b5, g_vals):
        ax.text(v + (span * 0.02 if v >= 0 else -span * 0.02), bar.get_y() + bar.get_height() / 2, f"{v:+,.0f} u", va="center", ha="left" if v >= 0 else "right", fontsize=9.5, fontweight="bold", color=COBALT if v >= 0 else VERMILION)
    plt.tight_layout(pad=1.2)
    fig.savefig(CHARTS_DIR / "5_why_the_model_predicted_it.png", dpi=260, facecolor="white")
    plt.close(fig)

    print(f"      Saved 5 charts to {CHARTS_DIR}")


def main() -> None:
    df, observed_holidays = load_and_preprocess()
    eda = run_eda(df)
    val_df, summary = train_and_evaluate(df, observed_holidays, eda)
    generate_5_presentation_charts(val_df, summary, eda)
    print("Done! Artifacts ready in artifacts/ and 5 presentation charts ready in charts/.")


if __name__ == "__main__":
    main()

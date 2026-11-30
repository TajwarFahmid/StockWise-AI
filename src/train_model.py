"""Reproduce InventoryPrediction.ipynb and export model, TreeSHAP, and full multi-metric evaluations.

Evaluates all 6 models on easy-to-explain operational & statistical metrics:
- Forecast Accuracy (1 - WAPE), MAE (units/day), RMSE (units/day), Typical % Error (MdAPE),
  Balanced % Error (sMAPE), MASE, R^2, WAPE, RMSLE, Bias
- Inventory & Operations Impact: Uncushioned Fill Rate (%), Unmet Demand / Stockout-Risk Units,
  Excess / Overstock Units, Within +-15% Hit Rate (%), Severe Under/Over Rates,
  Head-to-Head Win Rate vs. Simple Baseline, and Forecast Value Added (FVA)

Run from project root:
    python -m src.train_model
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

from src.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    EDA_JSON,
    FORECASTS_CSV,
    GROCERY_FAMILIES,
    MODEL_BUNDLE_PATH,
    MODEL_METADATA_JSON,
    RAW_DATA_DIR,
    TS_FEATURE_COLS,
    VAL_SHAP_PARQUET,
    VAL_START,
)
from src.metrics import METRIC_GLOSSARY, compute_forecast_metrics


def build_modeling_table(raw_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean, filter, and merge raw Favorita CSVs exactly as in InventoryPrediction.ipynb."""
    train = pd.read_csv(raw_dir / "train.csv", parse_dates=["date"])
    holidays = pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"])
    stores = pd.read_csv(raw_dir / "stores.csv")
    oil = pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"])

    # Remove store-days where the whole store sold nothing (closed)
    store_day_total = train.groupby(["store_nbr", "date"])["sales"].transform("sum")
    clean = train[store_day_total > 0]

    # Filter to 2015-06-01+, 14 core grocery families, drop store 52
    data = clean[
        (clean["date"] >= "2015-06-01")
        & (clean["family"].isin(GROCERY_FAMILIES))
        & (clean["store_nbr"] != 52)
    ].copy()

    # Merge stores
    df = data.merge(stores.rename(columns={"type": "store_type"}), on="store_nbr", how="left")

    # Merge daily forward/back-filled oil price
    oil_daily = (
        oil.set_index("date")["dcoilwtico"]
        .asfreq("D")
        .ffill()
        .bfill()
        .rename("oil_price")
        .reset_index()
    )
    df = df.merge(oil_daily, on="date", how="left")

    # Merge observed holidays by locale
    h = holidays[(~holidays["transferred"]) & (holidays["type"] != "Work Day")].copy()
    national = (
        h[h["locale"] == "National"][["date"]].drop_duplicates().assign(national_holiday=1)
    )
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
    flags = ["national_holiday", "regional_holiday", "local_holiday"]
    df[flags] = df[flags].fillna(0).astype(int)

    # Calendar columns
    df["dow"] = df["date"].dt.day_of_week
    df["month"] = df["date"].dt.month
    df["dom"] = df["date"].dt.day

    df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    assert len(df) == len(data), "A merge duplicated or dropped rows"
    return df, h


def attach_holiday_descriptions(val_df: pd.DataFrame, observed_holidays: pd.DataFrame) -> pd.Series:
    """Attach human-readable holiday/event descriptions for each validation row."""
    nat_map = (
        observed_holidays[observed_holidays["locale"] == "National"]
        .groupby("date")["description"]
        .apply(lambda s: "; ".join(dict.fromkeys(s.astype(str))))
        .to_dict()
    )
    reg_map = (
        observed_holidays[observed_holidays["locale"] == "Regional"]
        .groupby(["date", "locale_name"])["description"]
        .apply(lambda s: "; ".join(dict.fromkeys(s.astype(str))))
        .to_dict()
    )
    loc_map = (
        observed_holidays[observed_holidays["locale"] == "Local"]
        .groupby(["date", "locale_name"])["description"]
        .apply(lambda s: "; ".join(dict.fromkeys(s.astype(str))))
        .to_dict()
    )

    descs = []
    for dt, st, ct in zip(val_df["date"], val_df["state"], val_df["city"]):
        parts = []
        if dt in nat_map:
            parts.append(f"National: {nat_map[dt]}")
        if (dt, st) in reg_map:
            parts.append(f"Regional ({st}): {reg_map[(dt, st)]}")
        if (dt, ct) in loc_map:
            parts.append(f"Local ({ct}): {loc_map[(dt, ct)]}")
        descs.append(" | ".join(parts) if parts else "")
    return pd.Series(descs, index=val_df.index, name="holiday_desc")


def compute_eda_payload(df: pd.DataFrame) -> dict:
    """Compute EDA JSON payload from the training period exactly as in InventoryPrediction.ipynb."""
    eda_data = df[df["date"] < VAL_START].copy()
    eda_data["rel"] = eda_data["sales"] / eda_data.groupby(["store_nbr", "family"])["sales"].transform("mean")
    ym = eda_data["date"].dt.to_period("M")
    eda_data["rel_m"] = eda_data["sales"] / eda_data.groupby(["store_nbr", "family", ym])["sales"].transform("mean")

    daily = eda_data.groupby("date")["sales"].sum()
    promo_bins = pd.cut(eda_data["onpromotion"], [-1, 0, 2, 5, 10, 1e9], labels=["0", "1-2", "3-5", "6-10", "11+"])
    promo = eda_data.groupby(promo_bins, observed=True)["rel_m"].mean()

    is_payday = (eda_data["dom"] == 15) | eda_data["date"].dt.is_month_end
    is_holiday = eda_data[["national_holiday", "regional_holiday", "local_holiday"]].sum(axis=1) > 0
    eda_data["daytype"] = np.select([is_holiday, is_payday], ["Holiday/event", "Payday"], default="Normal day")
    daytype = eda_data.groupby("daytype")["rel_m"].mean().reindex(["Normal day", "Holiday/event", "Payday"])

    store_day = eda_data.groupby(["store_type", "store_nbr", "date"])["sales"].sum()
    store_type = store_day.groupby(level="store_type").mean()

    return {
        "daily": {"dates": daily.index.strftime("%Y-%m-%d").tolist(), "values": daily.round(0).tolist()},
        "weekday": eda_data.groupby("dow")["rel"].mean().reindex(range(7)).round(3).tolist(),
        "month": eda_data.groupby("month")["rel"].mean().reindex(range(1, 13)).round(3).tolist(),
        "promo": {"labels": promo.index.astype(str).tolist(), "values": promo.round(3).tolist()},
        "daytype": {"labels": daytype.index.tolist(), "values": daytype.round(3).tolist()},
        "family": [[f, round(float(t))] for f, t in eda_data.groupby("family")["sales"].sum().sort_values().items()],
        "store_type": {"labels": store_type.index.tolist(), "values": store_type.round(0).tolist()},
    }


def _segment_scorecards(val_export: pd.DataFrame) -> dict[str, list[dict]]:
    """Compute multi-metric scorecards across day types and store types."""
    day_segments = []
    seg_masks = [
        ("All Validation Days", np.ones(len(val_export), dtype=bool)),
        ("Normal Weekdays", (val_export["any_holiday"] == 0) & (val_export["is_weekend"] == 0) & (val_export["is_payday"] == 0)),
        ("Weekends (Sat–Sun)", val_export["is_weekend"] == 1),
        ("Holidays / Events", val_export["any_holiday"] == 1),
        ("Ecuador Paydays (15th / Month-End)", val_export["is_payday"] == 1),
    ]
    for label, mask in seg_masks:
        sub = val_export[mask]
        if len(sub) == 0:
            continue
        m = compute_forecast_metrics(
            sub["sales"].to_numpy(),
            sub["pred"].to_numpy(),
            y_baseline=sub["baseline"].to_numpy(),
            y_seasonal_naive=sub["sales_lag_21"].to_numpy(),
        )
        m["segment"] = label
        day_segments.append(m)

    store_type_segments = []
    for st_type, sub in val_export.groupby("store_type"):
        m = compute_forecast_metrics(
            sub["sales"].to_numpy(),
            sub["pred"].to_numpy(),
            y_baseline=sub["baseline"].to_numpy(),
            y_seasonal_naive=sub["sales_lag_21"].to_numpy(),
        )
        m["store_type"] = str(st_type)
        m["n_stores"] = int(sub["store_nbr"].nunique())
        store_type_segments.append(m)
    store_type_segments.sort(key=lambda r: r["store_type"])

    return {"by_day_type": day_segments, "by_store_type": store_type_segments}


def train_and_export(raw_dir: Path = RAW_DATA_DIR) -> dict:
    """Train OLS, Baseline LGBM, and Time-Series LGBM; export full multi-metric benchmarks + TreeSHAP."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("1/5 Building modeling table from raw Favorita CSVs...")
    df, observed_holidays = build_modeling_table(raw_dir)
    print(f"    Modeling table: {df.shape} | {df['store_nbr'].nunique()} stores | {df['family'].nunique()} families")

    # ---- Model 0: OLS Linear Regression ----
    print("2/5 Training Model 0 (OLS Linear Regression)...")
    ols_cat_cols = ["store_nbr", "family", "dow", "month"]
    ols_num_cols = ["onpromotion", "oil_price", "national_holiday", "regional_holiday", "local_holiday", "dom"]
    X_all_ols = pd.get_dummies(df[ols_cat_cols + ols_num_cols], columns=ols_cat_cols, drop_first=True)
    y_all_ols = np.log1p(df["sales"])
    train_mask_ols = df["date"] < VAL_START
    val_mask_ols = df["date"] >= VAL_START

    ols_model = LinearRegression()
    ols_model.fit(X_all_ols.loc[train_mask_ols], y_all_ols.loc[train_mask_ols])
    ols_val_preds_log = np.maximum(0.0, ols_model.predict(X_all_ols.loc[val_mask_ols]))
    ols_rmsle = float(root_mean_squared_error(y_all_ols.loc[val_mask_ols], ols_val_preds_log))
    print(f"    OLS Validation RMSLE: {ols_rmsle:.5f}")

    # ---- Model 1: Baseline LightGBM (no sales history) ----
    print("3/5 Training Model 1 (Baseline LightGBM, 14 features)...")
    base_df = df.copy()
    for col in ["store_nbr", "family", "city", "state", "store_type", "cluster"]:
        base_df[col] = base_df[col].astype("category")
    base_feature_cols = [
        "store_nbr", "family", "onpromotion",
        "city", "state", "store_type", "cluster",
        "oil_price", "national_holiday", "regional_holiday", "local_holiday",
        "dow", "month", "dom",
    ]
    train_mask = base_df["date"] < VAL_START
    val_mask = base_df["date"] >= VAL_START
    baseline_model = lgb.LGBMRegressor(
        n_estimators=1000,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    baseline_model.fit(
        base_df.loc[train_mask, base_feature_cols],
        np.log1p(base_df.loc[train_mask, "sales"]),
        eval_set=[(base_df.loc[val_mask, base_feature_cols], np.log1p(base_df.loc[val_mask, "sales"]))],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    base_val_preds_log = np.maximum(0.0, baseline_model.predict(base_df.loc[val_mask, base_feature_cols]))
    baseline_rmsle = float(root_mean_squared_error(np.log1p(base_df.loc[val_mask, "sales"]), base_val_preds_log))
    print(f"    Baseline LightGBM Validation RMSLE: {baseline_rmsle:.5f} (best_iter={baseline_model.best_iteration_})")

    # ---- Model 2: Time-Series LightGBM (22 refined features) ----
    print("4/5 Engineering 22 time-series features & training Model 2 (Time-Series LightGBM)...")
    ts_df = df.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)
    ts_df["any_holiday"] = (
        (ts_df["national_holiday"] == 1)
        | (ts_df["regional_holiday"] == 1)
        | (ts_df["local_holiday"] == 1)
    ).astype(int)

    meta_cols = ["city", "state", "store_type", "cluster", "oil_price", "national_holiday", "regional_holiday", "local_holiday"]
    meta_df = ts_df[meta_cols].copy()

    ts_df = ts_df.drop(columns=meta_cols)
    grp = ts_df.groupby(["store_nbr", "family"])

    for lag in [16, 17, 21, 28, 35]:
        ts_df[f"sales_lag_{lag}"] = grp["sales"].shift(lag)

    shifted_sales = grp["sales"].shift(16)
    shifted_grp = shifted_sales.groupby([ts_df["store_nbr"], ts_df["family"]])
    ts_df["sales_roll_mean_7"] = shifted_grp.transform(lambda s: s.rolling(7).mean())
    ts_df["sales_roll_mean_28"] = shifted_grp.transform(lambda s: s.rolling(28).mean())
    ts_df["sales_roll_std_7"] = shifted_grp.transform(lambda s: s.rolling(7).std())

    ts_df["promo_lag_1"] = grp["onpromotion"].shift(1).fillna(0)
    ts_df["promo_lead_1"] = grp["onpromotion"].shift(-1).fillna(0)
    ts_df["promo_roll_7"] = grp["onpromotion"].transform(lambda s: s.rolling(7, min_periods=1).sum())

    ts_df["is_weekend"] = (ts_df["dow"] >= 5).astype(int)
    ts_df["is_payday_15"] = (ts_df["dom"] == 15).astype(int)
    ts_df["is_month_end"] = ts_df["date"].dt.is_month_end.astype(int)
    ts_df["is_payday"] = ((ts_df["dom"] == 15) | ts_df["date"].dt.is_month_end).astype(int)

    for col in ["store_nbr", "family"]:
        ts_df[col] = ts_df[col].astype("category")

    valid_idx = ts_df.dropna(subset=["sales_lag_35", "sales_roll_mean_28"]).index
    model_df = ts_df.loc[valid_idx].copy()
    model_meta = meta_df.loc[valid_idx].copy()

    train_mask_ts = model_df["date"] < VAL_START
    val_mask_ts = model_df["date"] >= VAL_START

    X_train_ts = model_df.loc[train_mask_ts, TS_FEATURE_COLS]
    y_train_ts = np.log1p(model_df.loc[train_mask_ts, "sales"])
    X_val_ts = model_df.loc[val_mask_ts, TS_FEATURE_COLS]
    y_val_ts = np.log1p(model_df.loc[val_mask_ts, "sales"])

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
        X_train_ts,
        y_train_ts,
        eval_set=[(X_val_ts, y_val_ts)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    ts_val_preds_log_raw = ts_model.predict(X_val_ts)
    ts_val_preds_log = np.maximum(0.0, ts_val_preds_log_raw)
    ts_rmsle = float(root_mean_squared_error(y_val_ts, ts_val_preds_log))
    print(f"    Time-Series LightGBM Validation RMSLE: {ts_rmsle:.5f} (best_iter={ts_model.best_iteration_})")

    # ---- Exact TreeSHAP contributions via LightGBM native pred_contrib ----
    print("5/5 Computing exact TreeSHAP & comprehensive multi-metric benchmarks...")
    shap_matrix = ts_model.predict(X_val_ts, pred_contrib=True)
    shap_values = shap_matrix[:, :-1]
    shap_base = shap_matrix[:, -1]

    y_true = model_df.loc[val_mask_ts, "sales"].to_numpy(dtype=float)
    lags = model_df.loc[val_mask_ts, ["sales_lag_21", "sales_lag_28", "sales_lag_35"]]
    y_seasonal_naive = lags["sales_lag_21"].to_numpy(dtype=float)
    y_weekday_base = lags.mean(axis=1).to_numpy(dtype=float)

    pred_dict = {
        "LightGBM time-series": np.expm1(ts_val_preds_log),
        "LightGBM v1 (no sales history)": np.expm1(base_val_preds_log),
        "Weekday average (last 3 same weekdays)": y_weekday_base,
        "28-day rolling average (flat)": model_df.loc[val_mask_ts, "sales_roll_mean_28"].to_numpy(dtype=float),
        "Seasonal naive (same weekday, 3 wks ago)": y_seasonal_naive,
        "OLS linear regression": np.expm1(ols_val_preds_log),
    }

    benchmarks = []
    for name, preds in pred_dict.items():
        m = compute_forecast_metrics(
            y_true=y_true,
            y_pred=preds,
            y_baseline=y_weekday_base,
            y_seasonal_naive=y_seasonal_naive,
        )
        benchmarks.append(
            {
                "model": name,
                "forecast_accuracy_pct": m["forecast_accuracy_pct"],
                "wape": m["wape"],
                "wape_pct": m["wape_pct"],
                "mae_units": m["mae_units"],
                "rmse_units": m["rmse_units"],
                "smape_pct": m["smape_pct"],
                "mdape_pct": m["mdape_pct"],
                "mase": m["mase"],
                "r2": m["r2"],
                "rmsle": m["rmsle"],
                "bias": m["bias"],
                "bias_pct": m["bias_pct"],
                "fill_rate_pct": m["fill_rate_pct"],
                "unmet_demand_units": m["unmet_demand_units"],
                "excess_units": m["excess_units"],
                "within_15_pct_rate": m["within_15_pct_rate"],
                "within_20_pct_rate": m["within_20_pct_rate"],
                "severe_under_rate_pct": m["severe_under_rate_pct"],
                "severe_over_rate_pct": m["severe_over_rate_pct"],
                "win_rate_vs_baseline_pct": m["win_rate_vs_baseline_pct"],
            }
        )
    benchmarks.sort(key=lambda r: r["mae_units"])

    # Export validation features + all model predictions + exact TreeSHAP values
    val_export = model_df.loc[val_mask_ts, ["date"] + TS_FEATURE_COLS + ["sales"]].copy()
    val_export["store_nbr"] = val_export["store_nbr"].astype(str).astype(int)
    val_export["family"] = val_export["family"].astype(str)
    for c in meta_cols:
        val_export[c] = model_meta.loc[val_mask_ts, c].values
    val_export["holiday_desc"] = attach_holiday_descriptions(val_export, observed_holidays)
    val_export["pred"] = pred_dict["LightGBM time-series"]
    val_export["baseline"] = y_weekday_base
    val_export["lgbm_v1_pred"] = pred_dict["LightGBM v1 (no sales history)"]
    val_export["ols_pred"] = pred_dict["OLS linear regression"]
    val_export["pred_log_raw"] = ts_val_preds_log_raw
    val_export["shap_base_value"] = shap_base

    for i, feat in enumerate(TS_FEATURE_COLS):
        val_export[f"shap_{feat}"] = shap_values[:, i]

    val_export.to_parquet(VAL_SHAP_PARQUET, index=False)
    print(f"    Saved {VAL_SHAP_PARQUET} ({len(val_export):,} rows, {val_export.shape[1]} cols)")

    # Save forecasts.csv
    forecasts_out = val_export[["date", "store_nbr", "family", "sales", "pred", "baseline"]].copy()
    forecasts_out["date"] = forecasts_out["date"].dt.strftime("%Y-%m-%d")
    forecasts_out.to_csv(FORECASTS_CSV, index=False)

    # Save EDA JSON
    eda_payload = compute_eda_payload(df)
    EDA_JSON.write_text(json.dumps(eda_payload), encoding="utf-8")

    # Save trained LightGBM model bundle
    bundle = {
        "model": ts_model,
        "feature_cols": TS_FEATURE_COLS,
        "store_categories": list(X_train_ts["store_nbr"].cat.categories),
        "family_categories": list(X_train_ts["family"].cat.categories),
        "val_start": VAL_START,
        "best_iteration": int(ts_model.best_iteration_),
    }
    joblib.dump(bundle, MODEL_BUNDLE_PATH, compress=3)

    # Segment scorecards (day type & store type)
    segments = _segment_scorecards(val_export)

    split_imp = {feat: int(val) for feat, val in zip(TS_FEATURE_COLS, ts_model.feature_importances_)}
    shap_imp = {feat: round(float(np.mean(np.abs(shap_values[:, i]))), 5) for i, feat in enumerate(TS_FEATURE_COLS)}
    metadata = {
        "model_name": "Time-Series LightGBM (Model 2 — InventoryPrediction.ipynb)",
        "target_transform": "log1p(sales) -> expm1(max(0, pred_log))",
        "train_rows": int(len(X_train_ts)),
        "val_rows": int(len(X_val_ts)),
        "n_stores": int(val_export["store_nbr"].nunique()),
        "n_families": int(val_export["family"].nunique()),
        "val_start": VAL_START,
        "val_end": str(val_export["date"].max().date()),
        "train_start": "2015-06-01",
        "dropped_store": 52,
        "best_iteration": int(ts_model.best_iteration_),
        "hyperparameters": {
            "n_estimators": 1500,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "subsample_for_bin": 50000,
            "early_stopping_rounds": 50,
            "random_state": 42,
        },
        "benchmarks": benchmarks,
        "segment_scorecards": segments,
        "metric_glossary": METRIC_GLOSSARY,
        "feature_importance_splits": dict(sorted(split_imp.items(), key=lambda kv: kv[1], reverse=True)),
        "feature_importance_mean_abs_shap": dict(sorted(shap_imp.items(), key=lambda kv: kv[1], reverse=True)),
    }
    MODEL_METADATA_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"    Saved {MODEL_METADATA_JSON}")

    print("\nMulti-Metric Benchmark Summary (sorted by MAE):")
    print(f"{'Model':<40} {'Acc%':>6} {'MAE':>7} {'RMSE':>7} {'MdAPE':>7} {'Fill%':>7} {'±15%':>7} {'MASE':>6} {'R2':>6} {'Bias%':>7}")
    for r in benchmarks:
        print(
            f"{r['model']:<40} {r['forecast_accuracy_pct']:5.1f}% {r['mae_units']:7.1f} {r['rmse_units']:7.1f} "
            f"{r['mdape_pct']:6.1f}% {r['fill_rate_pct']:6.1f}% {r['within_15_pct_rate']:6.1f}% "
            f"{r['mase']:6.3f} {r['r2']:6.3f} {r['bias_pct']:+6.2f}%"
        )
    return metadata


if __name__ == "__main__":
    train_and_export()

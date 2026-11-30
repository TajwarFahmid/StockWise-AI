"""Deterministic analytics, comprehensive retail metrics, TreeSHAP explainability, and what-if simulation."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    EDA_JSON,
    FEATURE_GROUPS,
    FEATURE_LABELS,
    FORECASTS_CSV,
    MODEL_BUNDLE_PATH,
    MODEL_METADATA_JSON,
    SERVICE_LEVELS,
    TS_FEATURE_COLS,
    VAL_SHAP_PARQUET,
    WEEKDAY_NAMES,
)
from src.metrics import METRIC_GLOSSARY, compute_forecast_metrics


def compute_wape(df: pd.DataFrame, pred_col: str = "pred") -> float:
    actual_sum = float(df["sales"].sum())
    if actual_sum <= 0:
        return 0.0
    return float(np.abs(df["sales"] - df[pred_col]).sum() / actual_sum)


def compute_bias(df: pd.DataFrame, pred_col: str = "pred") -> float:
    actual_sum = float(df["sales"].sum())
    if actual_sum <= 0:
        return 0.0
    return float((df[pred_col].sum() - actual_sum) / actual_sum)


def compute_rmsle(df: pd.DataFrame, pred_col: str = "pred") -> float:
    if len(df) == 0:
        return 0.0
    y_true = np.maximum(0.0, df["sales"].to_numpy(dtype=float))
    y_pred = np.maximum(0.0, df[pred_col].to_numpy(dtype=float))
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def _sample_sd(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


@dataclass
class StockwiseDataStore:
    forecasts: pd.DataFrame
    eda: dict[str, Any]
    val_shap: pd.DataFrame | None
    model_bundle: dict[str, Any] | None
    metadata: dict[str, Any] | None

    @property
    def has_shap(self) -> bool:
        return self.val_shap is not None and len(self.val_shap) > 0

    @property
    def has_model(self) -> bool:
        return self.model_bundle is not None and "model" in self.model_bundle

    @property
    def stores(self) -> list[int]:
        return sorted(int(x) for x in self.forecasts["store_nbr"].unique())

    @property
    def families(self) -> list[str]:
        return sorted(str(x) for x in self.forecasts["family"].unique())

    @property
    def dates(self) -> list[str]:
        return sorted(str(x) for x in self.forecasts["date"].unique())

    def store_label(self, store_nbr: int) -> str:
        if self.has_shap:
            sub = self.val_shap[self.val_shap["store_nbr"] == int(store_nbr)]
            if len(sub) > 0:
                row = sub.iloc[0]
                return f"Store {store_nbr} ({row['city']}, Type {row['store_type']})"
        return f"Store {store_nbr}"

    def filter_forecasts(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> pd.DataFrame:
        df = self.forecasts
        if store_nbr is not None:
            df = df[df["store_nbr"] == int(store_nbr)]
        if family is not None and family.upper() != "ALL":
            df = df[df["family"].str.upper() == family.upper()]
        return df

    def filter_val_shap(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> pd.DataFrame:
        if not self.has_shap:
            return pd.DataFrame()
        df = self.val_shap
        if store_nbr is not None:
            df = df[df["store_nbr"] == int(store_nbr)]
        if family is not None and family.upper() != "ALL":
            df = df[df["family"].str.upper() == family.upper()]
        return df

    def compute_kpis(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> dict[str, Any]:
        """Compute complete statistical + inventory-risk + FVA metrics for any scope."""
        sel = self.filter_val_shap(store_nbr=store_nbr, family=family) if self.has_shap else self.filter_forecasts(store_nbr=store_nbr, family=family)
        if len(sel) == 0:
            return {"error": "No data matches the selected store/family filter."}

        y_true = sel["sales"].to_numpy(dtype=float)
        y_pred = sel["pred"].to_numpy(dtype=float)
        y_base = sel["baseline"].to_numpy(dtype=float) if ("baseline" in sel.columns and sel["baseline"].notna().all()) else None
        y_naive = sel["sales_lag_21"].to_numpy(dtype=float) if "sales_lag_21" in sel.columns else None

        metrics = compute_forecast_metrics(
            y_true=y_true,
            y_pred=y_pred,
            y_baseline=y_base,
            y_seasonal_naive=y_naive,
        )
        dates = sorted(sel["date"].astype(str).str.slice(0, 10).unique())
        metrics["scope"] = {
            "store_nbr": store_nbr,
            "store_label": self.store_label(store_nbr) if store_nbr is not None else "All 53 stores",
            "family": family if (family and family.upper() != "ALL") else "All 14 families",
            "date_start": str(dates[0]),
            "date_end": str(dates[-1]),
            "n_days": len(dates),
            "n_rows": int(len(sel)),
        }
        return metrics

    def daily_series(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> pd.DataFrame:
        sel = self.filter_forecasts(store_nbr=store_nbr, family=family)
        if len(sel) == 0:
            return pd.DataFrame(columns=["date", "sales", "pred", "baseline", "error", "abs_error"])
        agg_cols = {"sales": "sum", "pred": "sum"}
        if "baseline" in sel.columns:
            agg_cols["baseline"] = "sum"
        daily = sel.groupby("date", as_index=False).agg(agg_cols).sort_values("date")
        daily["error"] = daily["pred"] - daily["sales"]
        daily["abs_error"] = daily["error"].abs()
        daily["dow"] = pd.to_datetime(daily["date"]).dt.day_of_week
        daily["weekday"] = daily["dow"].map(lambda i: WEEKDAY_NAMES[int(i)])
        return daily

    def family_error_breakdown(self, store_nbr: int | None = None) -> pd.DataFrame:
        bs = self.filter_val_shap(store_nbr=store_nbr) if self.has_shap else self.filter_forecasts(store_nbr=store_nbr)
        rows = []
        has_base = "baseline" in bs.columns and bs["baseline"].notna().all()
        has_naive = "sales_lag_21" in bs.columns
        for fam, grp in bs.groupby("family"):
            m = compute_forecast_metrics(
                y_true=grp["sales"].to_numpy(dtype=float),
                y_pred=grp["pred"].to_numpy(dtype=float),
                y_baseline=grp["baseline"].to_numpy(dtype=float) if has_base else None,
                y_seasonal_naive=grp["sales_lag_21"].to_numpy(dtype=float) if has_naive else None,
            )
            m["family"] = str(fam)
            rows.append(m)
        df = pd.DataFrame(rows)
        if len(df) > 0:
            df = df.sort_values("wape", ascending=True).reset_index(drop=True)
        return df

    def day_type_breakdown(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> pd.DataFrame:
        """Compare model accuracy & inventory risk on Normal Weekdays, Weekends, Holidays, and Paydays."""
        if not self.has_shap:
            return pd.DataFrame()
        sub_all = self.filter_val_shap(store_nbr=store_nbr, family=family)
        if len(sub_all) == 0:
            return pd.DataFrame()

        masks = [
            ("Normal Weekdays", (sub_all["any_holiday"] == 0) & (sub_all["is_weekend"] == 0) & (sub_all["is_payday"] == 0)),
            ("Weekends (Sat–Sun)", sub_all["is_weekend"] == 1),
            ("Holidays / Events", sub_all["any_holiday"] == 1),
            ("Paydays (15th / Month-End)", sub_all["is_payday"] == 1),
        ]
        rows = []
        for label, mask in masks:
            g = sub_all[mask]
            if len(g) == 0:
                continue
            m = compute_forecast_metrics(
                y_true=g["sales"].to_numpy(dtype=float),
                y_pred=g["pred"].to_numpy(dtype=float),
                y_baseline=g["baseline"].to_numpy(dtype=float),
                y_seasonal_naive=g["sales_lag_21"].to_numpy(dtype=float),
            )
            m["segment"] = label
            rows.append(m)
        return pd.DataFrame(rows)

    def weekday_breakdown(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> pd.DataFrame:
        sel = self.filter_forecasts(store_nbr=store_nbr, family=family).copy()
        if len(sel) == 0:
            return pd.DataFrame(columns=["dow", "weekday", "sales", "pred", "bias_pct", "wape_pct"])
        sel["dow"] = pd.to_datetime(sel["date"]).dt.day_of_week
        rows = []
        for dow in range(7):
            g = sel[sel["dow"] == dow]
            if len(g) == 0:
                continue
            m = compute_forecast_metrics(
                y_true=g["sales"].to_numpy(dtype=float),
                y_pred=g["pred"].to_numpy(dtype=float),
                y_baseline=g["baseline"].to_numpy(dtype=float) if "baseline" in g.columns else None,
            )
            rows.append(
                {
                    "dow": dow,
                    "weekday": WEEKDAY_NAMES[dow],
                    "sales": float(g["sales"].sum()),
                    "pred": float(g["pred"].sum()),
                    "baseline": float(g["baseline"].sum()) if "baseline" in g.columns else np.nan,
                    "forecast_accuracy_pct": m["forecast_accuracy_pct"],
                    "wape_pct": m["wape_pct"],
                    "mae_units": m["mae_units"],
                    "fill_rate_pct": m["fill_rate_pct"],
                    "bias_pct": m["bias_pct"],
                }
            )
        return pd.DataFrame(rows)

    def compute_restock_table(
        self,
        store_nbr: int | None = None,
        days_to_cover: int = 7,
        service_level: str = "90%",
        stock_on_hand_days: float = 2.0,
        family: str | None = None,
    ) -> pd.DataFrame:
        """Exact restock calculation matching dashboard_final.html."""
        z = SERVICE_LEVELS.get(service_level, 1.28)
        days_to_cover = max(1, min(16, int(days_to_cover)))
        stock_on_hand_days = max(0.0, float(stock_on_hand_days))

        bs = self.filter_forecasts(store_nbr=store_nbr, family=family)
        rows = []
        for fam, grp in bs.groupby("family"):
            dd = grp.groupby("date", as_index=False).agg({"sales": "sum", "pred": "sum"}).sort_values("date")
            first = dd.iloc[:days_to_cover]
            demand = float(first["pred"].sum())
            err_sd = _sample_sd((dd["sales"] - dd["pred"]).to_numpy(dtype=float))
            safety = z * err_sd * math.sqrt(days_to_cover)
            on_hand = stock_on_hand_days * demand / max(1, len(first))
            order_qty = max(0, round(demand + safety - on_hand))
            low = stock_on_hand_days < (days_to_cover / 2.0)
            rows.append(
                {
                    "family": str(fam),
                    "forecast_demand": round(demand),
                    "safety_stock": round(safety),
                    "stock_on_hand": round(on_hand),
                    "order_quantity": int(order_qty),
                    "status": "Low stock" if low else "OK",
                    "daily_error_sd": round(err_sd, 1),
                    "days_to_cover": days_to_cover,
                    "service_level": service_level,
                    "z_score": z,
                    "stock_on_hand_days": stock_on_hand_days,
                }
            )
        out = pd.DataFrame(rows)
        if len(out) > 0:
            out = out.sort_values("order_quantity", ascending=False).reset_index(drop=True)
        return out

    def explain_prediction(
        self,
        store_nbr: int,
        family: str,
        date: str,
    ) -> dict[str, Any]:
        """Return exact TreeSHAP feature breakdown + context for one store-family-date prediction."""
        if not self.has_shap:
            return {
                "error": (
                    "Detailed TreeSHAP artifacts are not generated yet. "
                    "Run `python -m src.train_model` to build `artifacts/val_features_and_shap.parquet`."
                )
            }

        date_str = str(date)[:10]
        df = self.val_shap
        mask = (
            (df["store_nbr"] == int(store_nbr))
            & (df["family"].str.upper() == family.upper())
            & (df["date"].astype(str).str.slice(0, 10) == date_str)
        )
        matched = df[mask]
        if len(matched) == 0:
            return {
                "error": (
                    f"No validation prediction found for Store {store_nbr}, family '{family}', date '{date_str}'. "
                    f"Valid dates are {self.dates[0]} to {self.dates[-1]} (53 stores, excluding store 52)."
                )
            }

        row = matched.iloc[0]
        base_log = float(row["shap_base_value"])
        pred_log_raw = float(row["pred_log_raw"])
        base_units = float(np.expm1(max(0.0, base_log)))
        pred_units = float(row["pred"])
        actual_units = float(row["sales"])
        baseline_units = float(row["baseline"])

        total_log_delta = pred_log_raw - base_log
        total_unit_delta = pred_units - base_units

        contributions = []
        group_totals_log: dict[str, float] = {}
        for feat in TS_FEATURE_COLS:
            shap_val = float(row[f"shap_{feat}"])
            pct_lift = float((math.exp(shap_val) - 1.0) * 100.0)
            unit_impact = (
                total_unit_delta * (shap_val / total_log_delta)
                if abs(total_log_delta) > 1e-9
                else 0.0
            )
            raw_val = row[feat]
            if isinstance(raw_val, (np.floating, float)):
                clean_val: Any = round(float(raw_val), 2)
            elif isinstance(raw_val, (np.integer, int)):
                clean_val = int(raw_val)
            else:
                clean_val = str(raw_val)

            grp = FEATURE_GROUPS.get(feat, "Other")
            group_totals_log[grp] = group_totals_log.get(grp, 0.0) + shap_val

            contributions.append(
                {
                    "feature": feat,
                    "label": FEATURE_LABELS.get(feat, feat),
                    "group": grp,
                    "value": clean_val,
                    "shap_log": round(shap_val, 5),
                    "pct_lift": round(pct_lift, 2),
                    "approx_unit_impact": round(unit_impact, 1),
                    "direction": "increases" if shap_val > 0 else "decreases" if shap_val < 0 else "neutral",
                }
            )

        contributions.sort(key=lambda c: abs(c["shap_log"]), reverse=True)

        group_summary = [
            {
                "group": grp,
                "shap_log": round(val, 5),
                "pct_lift": round((math.exp(val) - 1.0) * 100.0, 2),
                "approx_unit_impact": round(
                    total_unit_delta * (val / total_log_delta) if abs(total_log_delta) > 1e-9 else 0.0, 1
                ),
            }
            for grp, val in sorted(group_totals_log.items(), key=lambda kv: abs(kv[1]), reverse=True)
        ]

        model_abs_err = abs(actual_units - pred_units)
        base_abs_err = abs(actual_units - baseline_units)
        vs_baseline_diff = pred_units - baseline_units

        dow_int = int(row["dow"])
        return {
            "store_nbr": int(row["store_nbr"]),
            "city": str(row["city"]),
            "state": str(row["state"]),
            "store_type": str(row["store_type"]),
            "cluster": int(row["cluster"]),
            "family": str(row["family"]),
            "date": date_str,
            "weekday": WEEKDAY_NAMES[dow_int],
            "holiday_desc": str(row["holiday_desc"]) if pd.notna(row["holiday_desc"]) else "",
            "actual_sales": round(actual_units, 2),
            "model_forecast": round(pred_units, 2),
            "simple_baseline": round(baseline_units, 2),
            "lgbm_v1_forecast": round(float(row["lgbm_v1_pred"]), 2),
            "ols_forecast": round(float(row["ols_pred"]), 2),
            "forecast_error_units": round(pred_units - actual_units, 2),
            "forecast_error_pct": round(((pred_units - actual_units) / actual_units * 100.0), 2) if actual_units > 0 else None,
            "model_vs_baseline_units": round(vs_baseline_diff, 2),
            "model_beat_baseline": bool(model_abs_err < base_abs_err),
            "error_saved_vs_baseline_units": round(base_abs_err - model_abs_err, 2),
            "shap_base_log": round(base_log, 5),
            "shap_base_units": round(base_units, 2),
            "pred_log_raw": round(pred_log_raw, 5),
            "top_positive_drivers": [c for c in contributions if c["shap_log"] > 0][:5],
            "top_negative_drivers": [c for c in contributions if c["shap_log"] < 0][:5],
            "all_contributions": contributions,
            "group_summary": group_summary,
            "key_context": {
                "onpromotion": int(row["onpromotion"]),
                "promo_lag_1": float(row["promo_lag_1"]),
                "promo_lead_1": float(row["promo_lead_1"]),
                "promo_roll_7": float(row["promo_roll_7"]),
                "any_holiday": int(row["any_holiday"]),
                "is_weekend": int(row["is_weekend"]),
                "is_payday": int(row["is_payday"]),
                "sales_lag_16": round(float(row["sales_lag_16"]), 1),
                "sales_lag_21": round(float(row["sales_lag_21"]), 1),
                "sales_lag_28": round(float(row["sales_lag_28"]), 1),
                "sales_lag_35": round(float(row["sales_lag_35"]), 1),
                "sales_roll_mean_7": round(float(row["sales_roll_mean_7"]), 1),
                "sales_roll_mean_28": round(float(row["sales_roll_mean_28"]), 1),
                "sales_roll_std_7": round(float(row["sales_roll_std_7"]), 1),
            },
        }

    def simulate_what_if(
        self,
        store_nbr: int,
        family: str,
        date: str,
        overrides: dict[str, float | int],
        sync_promo_roll_7: bool = True,
    ) -> dict[str, Any]:
        """Run a live counterfactual prediction with the trained Time-Series LightGBM model."""
        if not (self.has_shap and self.has_model):
            return {
                "error": (
                    "Trained LightGBM bundle is not available. "
                    "Run `python -m src.train_model` to enable live what-if simulations."
                )
            }

        date_str = str(date)[:10]
        df = self.val_shap
        mask = (
            (df["store_nbr"] == int(store_nbr))
            & (df["family"].str.upper() == family.upper())
            & (df["date"].astype(str).str.slice(0, 10) == date_str)
        )
        matched = df[mask]
        if len(matched) == 0:
            return {"error": f"No validation row found for Store {store_nbr}, {family}, {date_str}."}

        row = matched.iloc[0]
        bundle = self.model_bundle
        model = bundle["model"]
        feature_cols = bundle["feature_cols"]

        base_dict = {col: row[col] for col in feature_cols}
        mod_dict = dict(base_dict)

        applied_changes: dict[str, dict[str, Any]] = {}
        allowed_numeric = [c for c in feature_cols if c not in ("store_nbr", "family")]

        for key, new_val in overrides.items():
            if key not in allowed_numeric:
                continue
            old_val = float(base_dict[key])
            new_num = float(new_val)
            if abs(new_num - old_val) > 1e-9:
                mod_dict[key] = new_num
                applied_changes[key] = {"old": round(old_val, 2), "new": round(new_num, 2)}

        if (
            sync_promo_roll_7
            and "onpromotion" in applied_changes
            and "promo_roll_7" not in overrides
        ):
            delta = float(mod_dict["onpromotion"]) - float(base_dict["onpromotion"])
            new_roll = max(0.0, float(base_dict["promo_roll_7"]) + delta)
            mod_dict["promo_roll_7"] = new_roll
            applied_changes["promo_roll_7"] = {
                "old": round(float(base_dict["promo_roll_7"]), 2),
                "new": round(new_roll, 2),
                "note": "auto-synced with onpromotion change",
            }

        if "is_payday" in applied_changes and "is_payday_15" not in overrides and "is_month_end" not in overrides:
            if float(mod_dict["is_payday"]) == 0:
                mod_dict["is_payday_15"] = 0
                mod_dict["is_month_end"] = 0

        X_pair = pd.DataFrame([base_dict, mod_dict])[feature_cols]
        X_pair["store_nbr"] = pd.Categorical(
            X_pair["store_nbr"].astype(int), categories=bundle["store_categories"]
        )
        X_pair["family"] = pd.Categorical(
            X_pair["family"].astype(str), categories=bundle["family_categories"]
        )
        for col in allowed_numeric:
            X_pair[col] = pd.to_numeric(X_pair[col], errors="coerce")

        preds_log = np.maximum(0.0, model.predict(X_pair))
        preds_units = np.expm1(preds_log)
        shap_pair = model.predict(X_pair, pred_contrib=True)

        orig_pred = float(preds_units[0])
        new_pred = float(preds_units[1])
        delta_units = new_pred - orig_pred
        delta_pct = (delta_units / orig_pred * 100.0) if orig_pred > 0 else 0.0

        shap_shifts = []
        for idx, feat in enumerate(feature_cols):
            diff_log = float(shap_pair[1, idx] - shap_pair[0, idx])
            if abs(diff_log) >= 1e-4:
                shap_shifts.append(
                    {
                        "feature": feat,
                        "label": FEATURE_LABELS.get(feat, feat),
                        "shap_log_delta": round(diff_log, 5),
                        "pct_effect": round((math.exp(diff_log) - 1.0) * 100.0, 2),
                    }
                )
        shap_shifts.sort(key=lambda x: abs(x["shap_log_delta"]), reverse=True)

        return {
            "store_nbr": int(store_nbr),
            "family": str(row["family"]),
            "date": date_str,
            "actual_sales": round(float(row["sales"]), 2),
            "original_forecast": round(orig_pred, 2),
            "scenario_forecast": round(new_pred, 2),
            "delta_units": round(delta_units, 2),
            "delta_pct": round(delta_pct, 2),
            "applied_changes": applied_changes,
            "top_shap_shifts": shap_shifts[:8],
        }

    def find_notable_predictions(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
        mode: str = "largest_errors",
        top_n: int = 8,
    ) -> list[dict[str, Any]]:
        """Find standout predictions (errors, biggest wins vs baseline, stockout/waste risks)."""
        src = self.val_shap if self.has_shap else self.forecasts
        df = src.copy()
        if store_nbr is not None:
            df = df[df["store_nbr"] == int(store_nbr)]
        if family is not None and family.upper() != "ALL":
            df = df[df["family"].str.upper() == family.upper()]
        if len(df) == 0:
            return []

        df["date_str"] = df["date"].astype(str).str.slice(0, 10)
        df["err_units"] = df["pred"] - df["sales"]
        df["abs_err"] = df["err_units"].abs()
        df["pct_err"] = np.where(df["sales"] > 0, df["abs_err"] / df["sales"] * 100.0, np.nan)
        df["base_abs_err"] = (df["baseline"] - df["sales"]).abs() if "baseline" in df.columns else np.nan
        df["err_saved_vs_base"] = df["base_abs_err"] - df["abs_err"]

        if mode == "largest_errors":
            ranked = df.sort_values("abs_err", ascending=False)
        elif mode == "largest_pct_errors":
            ranked = df[df["sales"] >= 20].sort_values("pct_err", ascending=False)
        elif mode == "biggest_wins_vs_baseline":
            ranked = df.sort_values("err_saved_vs_base", ascending=False)
        elif mode == "biggest_losses_vs_baseline":
            ranked = df.sort_values("err_saved_vs_base", ascending=True)
        elif mode == "underforecasts":
            ranked = df.sort_values("err_units", ascending=True)
        elif mode == "overforecasts":
            ranked = df.sort_values("err_units", ascending=False)
        else:
            ranked = df.sort_values("abs_err", ascending=False)

        results = []
        for _, r in ranked.head(max(1, min(25, int(top_n)))).iterrows():
            item = {
                "date": r["date_str"],
                "store_nbr": int(r["store_nbr"]),
                "family": str(r["family"]),
                "actual_sales": round(float(r["sales"]), 1),
                "model_forecast": round(float(r["pred"]), 1),
                "simple_baseline": round(float(r["baseline"]), 1) if "baseline" in r and pd.notna(r["baseline"]) else None,
                "error_units": round(float(r["err_units"]), 1),
                "abs_error_units": round(float(r["abs_err"]), 1),
                "error_saved_vs_baseline": round(float(r["err_saved_vs_base"]), 1) if pd.notna(r["err_saved_vs_base"]) else None,
            }
            if self.has_shap:
                item["city"] = str(r["city"])
                item["onpromotion"] = int(r["onpromotion"])
                item["any_holiday"] = int(r["any_holiday"])
                item["holiday_desc"] = str(r["holiday_desc"]) if pd.notna(r["holiday_desc"]) else ""
            results.append(item)
        return results

    def store_ranking(
        self,
        family: str | None = None,
        metric: str = "accuracy",
        ascending: bool = False,
        top_n: int = 10,
    ) -> list[dict[str, Any]]:
        """Rank stores by accuracy, MAE, RMSE, fill rate, hit rate, win rate, WAPE, bias, volume, or improvement."""
        df = self.filter_val_shap(family=family) if self.has_shap else self.filter_forecasts(family=family)
        has_base = "baseline" in df.columns and df["baseline"].notna().all()
        has_naive = "sales_lag_21" in df.columns

        rows = []
        for st, grp in df.groupby("store_nbr"):
            st_int = int(st)
            m = compute_forecast_metrics(
                y_true=grp["sales"].to_numpy(dtype=float),
                y_pred=grp["pred"].to_numpy(dtype=float),
                y_baseline=grp["baseline"].to_numpy(dtype=float) if has_base else None,
                y_seasonal_naive=grp["sales_lag_21"].to_numpy(dtype=float) if has_naive else None,
            )
            row = {
                "store_nbr": st_int,
                "actual_units": m["actual_units"],
                "forecast_units": m["forecast_units"],
                "forecast_accuracy_pct": m["forecast_accuracy_pct"],
                "wape_pct": m["wape_pct"],
                "mae_units": m["mae_units"],
                "rmse_units": m["rmse_units"],
                "mdape_pct": m["mdape_pct"],
                "fill_rate_pct": m["fill_rate_pct"],
                "within_15_pct_rate": m["within_15_pct_rate"],
                "unmet_demand_units": m["unmet_demand_units"],
                "excess_units": m["excess_units"],
                "baseline_wape_pct": m.get("baseline_wape_pct"),
                "wape_reduction_pct": m.get("wape_reduction_pct", 0.0),
                "win_rate_vs_baseline_pct": m.get("win_rate_vs_baseline_pct", 0.0),
                "bias_pct": m["bias_pct"],
                "rmsle": m["rmsle"],
            }
            if self.has_shap:
                r0 = grp.iloc[0]
                row.update(
                    {
                        "city": str(r0["city"]),
                        "state": str(r0["state"]),
                        "store_type": str(r0["store_type"]),
                        "cluster": int(r0["cluster"]),
                    }
                )
            rows.append(row)

        sort_map = {
            "accuracy": "forecast_accuracy_pct",
            "wape": "wape_pct",
            "mae": "mae_units",
            "rmse": "rmse_units",
            "fill_rate": "fill_rate_pct",
            "hit_rate": "within_15_pct_rate",
            "win_rate": "win_rate_vs_baseline_pct",
            "bias": "bias_pct",
            "volume": "actual_units",
            "improvement": "wape_reduction_pct",
            "unmet_units": "unmet_demand_units",
            "excess_units": "excess_units",
            "rmsle": "rmsle",
        }
        sort_col = sort_map.get(metric, "forecast_accuracy_pct")
        rows.sort(key=lambda r: r[sort_col], reverse=not ascending)
        return rows[: max(1, min(53, int(top_n)))]

    def get_model_overview(self) -> dict[str, Any]:
        """Return model architecture, full multi-metric benchmarks, segment scorecards, and EDA highlights."""
        overall_kpis = self.compute_kpis()
        eda = self.eda or {}
        eda_summary = {}
        if "weekday" in eda:
            wk = eda["weekday"]
            wkend = (wk[5] + wk[6]) / 2.0
            wkdy = sum(wk[:5]) / 5.0
            eda_summary["weekend_lift_pct"] = round((wkend / wkdy - 1.0) * 100.0, 1)
            eda_summary["weekday_index"] = dict(zip(WEEKDAY_NAMES, wk))
        if "promo" in eda:
            pv = eda["promo"]["values"]
            eda_summary["heavy_promo_vs_none_pct"] = round((pv[-1] / pv[0] - 1.0) * 100.0, 1)
        if "daytype" in eda:
            dv = eda["daytype"]["values"]
            eda_summary["holiday_vs_normal_pct"] = round((dv[1] / dv[0] - 1.0) * 100.0, 1)
            eda_summary["payday_vs_normal_pct"] = round((dv[2] / dv[0] - 1.0) * 100.0, 1)

        if self.metadata:
            top_shap = [
                {
                    "feature": k,
                    "label": FEATURE_LABELS.get(k, k),
                    "mean_abs_shap_log": v,
                    "approx_avg_pct_effect": round((math.exp(v) - 1.0) * 100.0, 2),
                }
                for k, v in list(self.metadata.get("feature_importance_mean_abs_shap", {}).items())[:10]
            ]
            top_splits = [
                {"feature": k, "label": FEATURE_LABELS.get(k, k), "splits": v}
                for k, v in list(self.metadata.get("feature_importance_splits", {}).items())[:10]
            ]
            return {
                "model_name": self.metadata.get("model_name"),
                "target_transform": self.metadata.get("target_transform"),
                "train_rows": self.metadata.get("train_rows"),
                "val_rows": self.metadata.get("val_rows"),
                "n_stores": self.metadata.get("n_stores"),
                "n_families": self.metadata.get("n_families"),
                "dropped_store": self.metadata.get("dropped_store"),
                "val_window": f"{self.metadata.get('val_start')} to {self.metadata.get('val_end')}",
                "best_iteration": self.metadata.get("best_iteration"),
                "overall_kpis": overall_kpis,
                "benchmarks": self.metadata.get("benchmarks", []),
                "segment_scorecards": self.metadata.get("segment_scorecards", {}),
                "metric_glossary": METRIC_GLOSSARY,
                "top_features_by_shap": top_shap,
                "top_features_by_splits": top_splits,
                "eda_highlights": eda_summary,
                "shap_available": self.has_shap,
                "what_if_available": self.has_model,
            }

        return {
            "model_name": "Time-Series LightGBM (Model 2 — InventoryPrediction.ipynb)",
            "overall_kpis": overall_kpis,
            "metric_glossary": METRIC_GLOSSARY,
            "eda_highlights": eda_summary,
            "shap_available": self.has_shap,
            "what_if_available": self.has_model,
        }


def load_datastore(
    forecasts_path: Path = FORECASTS_CSV,
    eda_path: Path = EDA_JSON,
    val_shap_path: Path = VAL_SHAP_PARQUET,
    model_bundle_path: Path = MODEL_BUNDLE_PATH,
    metadata_path: Path = MODEL_METADATA_JSON,
) -> StockwiseDataStore:
    """Load forecasts, EDA JSON, and optional TreeSHAP/model artifacts."""
    forecasts = pd.read_csv(forecasts_path)
    forecasts["date"] = forecasts["date"].astype(str).str.slice(0, 10)
    forecasts["store_nbr"] = forecasts["store_nbr"].astype(int)
    forecasts["family"] = forecasts["family"].astype(str)

    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}

    val_shap = pd.read_parquet(val_shap_path) if val_shap_path.exists() else None
    if val_shap is not None and "date" in val_shap.columns:
        val_shap["date"] = pd.to_datetime(val_shap["date"]).dt.strftime("%Y-%m-%d")

    model_bundle = joblib.load(model_bundle_path) if model_bundle_path.exists() else None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else None

    return StockwiseDataStore(
        forecasts=forecasts,
        eda=eda,
        val_shap=val_shap,
        model_bundle=model_bundle,
        metadata=metadata,
    )

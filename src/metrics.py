"""Comprehensive retail demand forecasting & inventory risk metrics.

Goes well beyond RMSLE and WAPE to capture:
1. Scale-dependent & scale-independent statistical accuracy (MAE, RMSE, sMAPE, MdAPE, MASE, R2, WAPE, RMSLE)
2. Inventory & operations impact (Uncushioned Fill Rate, Unmet Demand / Stockout-Risk Units,
   Excess / Overstock Units, Severe Under/Over-Forecast Rates, Within-10%/15%/20% Hit Rates)
3. Forecast Value Added (FVA) & Head-to-Head Win Rate vs. simple baseline
"""
from __future__ import annotations

from typing import Any

import numpy as np

METRIC_GLOSSARY: dict[str, dict[str, str]] = {
    "forecast_accuracy_pct": {
        "label": "Forecast Accuracy (1 − WAPE)",
        "category": "Accuracy",
        "direction": "higher_is_better",
        "plain_english": "Overall volume-weighted forecast accuracy (100% − WAPE).",
    },
    "wape_pct": {
        "label": "WAPE (%)",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "Total absolute unit error divided by total actual units sold.",
    },
    "mae_units": {
        "label": "MAE (units/day)",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "Average unit miss per store-family-day.",
    },
    "rmse_units": {
        "label": "RMSE (units/day)",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "Penalizes large spike misses (critical for holiday/weekend rushes).",
    },
    "smape_pct": {
        "label": "sMAPE (%)",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "Balanced symmetric % error across both small and large categories.",
    },
    "mdape_pct": {
        "label": "MdAPE (%)",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "Typical (median) % error on an individual store-aisle-day, robust to outliers.",
    },
    "mase": {
        "label": "MASE (vs. Seasonal Naive)",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "MAE divided by seasonal-naive MAE; values below 1.0 beat the naive rule.",
    },
    "r2": {
        "label": "R² (Variance Explained)",
        "category": "Accuracy",
        "direction": "higher_is_better",
        "plain_english": "Share of daily sales variation explained by the model (1.00 = perfect).",
    },
    "rmsle": {
        "label": "RMSLE",
        "category": "Accuracy",
        "direction": "lower_is_better",
        "plain_english": "Log-scale error metric used during model training.",
    },
    "bias_pct": {
        "label": "Forecast Bias (%)",
        "category": "Inventory & Risk",
        "direction": "closer_to_zero",
        "plain_english": "Net over-forecast (+) vs. under-forecast (−) across total volume.",
    },
    "fill_rate_pct": {
        "label": "Uncushioned Fill Rate (%)",
        "category": "Inventory & Risk",
        "direction": "higher_is_better",
        "plain_english": "Share of customer unit demand satisfied by the point forecast before safety stock.",
    },
    "unmet_demand_units": {
        "label": "Unmet Demand / Stockout-Risk Units",
        "category": "Inventory & Risk",
        "direction": "lower_is_better",
        "plain_english": "Total units where actual demand exceeded the forecast (stockout exposure).",
    },
    "excess_units": {
        "label": "Excess / Overstock Units",
        "category": "Inventory & Risk",
        "direction": "lower_is_better",
        "plain_english": "Total units where the forecast exceeded actual sales (waste/markdown exposure).",
    },
    "within_15_pct_rate": {
        "label": "Within ±15% Hit Rate (%)",
        "category": "Inventory & Risk",
        "direction": "higher_is_better",
        "plain_english": "Percentage of store-aisle-days forecasted within 15% of actual demand.",
    },
    "severe_under_rate_pct": {
        "label": "Severe Stockout-Risk Days (>15% under)",
        "category": "Inventory & Risk",
        "direction": "lower_is_better",
        "plain_english": "Share of days where the forecast fell more than 15% short of actual demand.",
    },
    "severe_over_rate_pct": {
        "label": "Severe Overstock-Risk Days (>15% over)",
        "category": "Inventory & Risk",
        "direction": "lower_is_better",
        "plain_english": "Share of days where the forecast overshot actual demand by more than 15%.",
    },
    "win_rate_vs_baseline_pct": {
        "label": "Win Rate vs. Simple Baseline (%)",
        "category": "Value Added",
        "direction": "higher_is_better",
        "plain_english": "Share of store-aisle-days where the model beat the 3-week weekday baseline.",
    },
}


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_baseline: np.ndarray | None = None,
    y_seasonal_naive: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute a complete statistical + operational inventory metric suite."""
    yt = np.maximum(0.0, np.asarray(y_true, dtype=float))
    yp = np.maximum(0.0, np.asarray(y_pred, dtype=float))
    n = len(yt)
    if n == 0:
        return {}

    err = yp - yt
    abs_err = np.abs(err)
    actual_sum = float(yt.sum())
    pred_sum = float(yp.sum())

    # 1. Core Statistical Metrics
    wape = float(abs_err.sum() / actual_sum) if actual_sum > 0 else 0.0
    forecast_accuracy = max(0.0, 1.0 - wape)
    bias = float((pred_sum - actual_sum) / actual_sum) if actual_sum > 0 else 0.0
    mae = float(abs_err.mean())
    rmse = float(np.sqrt(np.mean(err ** 2)))
    rmsle = float(np.sqrt(np.mean((np.log1p(yp) - np.log1p(yt)) ** 2)))

    # sMAPE (bounded 0-200%, safe when sales == 0)
    denom_s = np.abs(yt) + np.abs(yp)
    smape_arr = np.zeros_like(abs_err, dtype=float)
    np.divide(2.0 * abs_err, denom_s, out=smape_arr, where=denom_s > 0)
    smape = float(np.mean(smape_arr))

    # Relative % error on positive sales rows
    pos = yt > 0
    if np.any(pos):
        rel_err = abs_err[pos] / yt[pos]
        signed_rel_err = err[pos] / yt[pos]
        mdape = float(np.median(rel_err))
        within_10 = float(np.mean(rel_err <= 0.10))
        within_15 = float(np.mean(rel_err <= 0.15))
        within_20 = float(np.mean(rel_err <= 0.20))
        severe_under = float(np.mean(signed_rel_err < -0.15))
        severe_over = float(np.mean(signed_rel_err > 0.15))
    else:
        mdape = within_10 = within_15 = within_20 = severe_under = severe_over = 0.0

    # R^2
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    # 2. Inventory & Operational Risk Metrics
    unmet_units = float(np.maximum(0.0, yt - yp).sum())
    excess_units = float(np.maximum(0.0, yp - yt).sum())
    fulfilled_units = float(np.minimum(yt, yp).sum())
    fill_rate = float(fulfilled_units / actual_sum) if actual_sum > 0 else 0.0
    unmet_pct = float(unmet_units / actual_sum) if actual_sum > 0 else 0.0
    excess_pct = float(excess_units / actual_sum) if actual_sum > 0 else 0.0
    under_days_pct = float(np.mean(yp < yt))
    over_days_pct = float(np.mean(yp > yt))
    tracking_signal = float(err.sum() / mae) if mae > 0 else 0.0

    out: dict[str, Any] = {
        "n_rows": int(n),
        "actual_units": round(actual_sum, 1),
        "forecast_units": round(pred_sum, 1),
        "unit_diff": round(pred_sum - actual_sum, 1),
        # Accuracy
        "wape": round(wape, 5),
        "wape_pct": round(wape * 100.0, 2),
        "forecast_accuracy_pct": round(forecast_accuracy * 100.0, 2),
        "mae_units": round(mae, 2),
        "rmse_units": round(rmse, 2),
        "smape_pct": round(smape * 100.0, 2),
        "mdape_pct": round(mdape * 100.0, 2),
        "r2": round(r2, 4),
        "rmsle": round(rmsle, 5),
        # Bias & Inventory Risk
        "bias": round(bias, 5),
        "bias_pct": round(bias * 100.0, 2),
        "bias_interpretation": (
            "Under-forecasting (stockout risk)"
            if bias < -0.005
            else "Over-forecasting (overstock/waste risk)"
            if bias > 0.005
            else "Nearly unbiased"
        ),
        "fill_rate_pct": round(fill_rate * 100.0, 2),
        "unmet_demand_units": round(unmet_units, 1),
        "unmet_demand_pct": round(unmet_pct * 100.0, 2),
        "excess_units": round(excess_units, 1),
        "excess_units_pct": round(excess_pct * 100.0, 2),
        "within_10_pct_rate": round(within_10 * 100.0, 2),
        "within_15_pct_rate": round(within_15 * 100.0, 2),
        "within_20_pct_rate": round(within_20 * 100.0, 2),
        "under_forecast_days_pct": round(under_days_pct * 100.0, 2),
        "over_forecast_days_pct": round(over_days_pct * 100.0, 2),
        "severe_under_rate_pct": round(severe_under * 100.0, 2),
        "severe_over_rate_pct": round(severe_over * 100.0, 2),
        "tracking_signal": round(tracking_signal, 1),
    }

    # 3. MASE vs seasonal naive (or baseline fallback if seasonal naive not provided)
    ref_naive = y_seasonal_naive if y_seasonal_naive is not None else y_baseline
    if ref_naive is not None:
        naive_mae = float(np.abs(yt - np.maximum(0.0, np.asarray(ref_naive, dtype=float))).mean())
        out["mase"] = round(mae / naive_mae, 4) if naive_mae > 0 else None
    else:
        out["mase"] = None

    # 4. Head-to-head comparison & Forecast Value Added (FVA) vs simple baseline
    if y_baseline is not None:
        yb = np.maximum(0.0, np.asarray(y_baseline, dtype=float))
        b_abs_err = np.abs(yb - yt)
        b_wape = float(b_abs_err.sum() / actual_sum) if actual_sum > 0 else 0.0
        b_mae = float(b_abs_err.mean())
        b_rmse = float(np.sqrt(np.mean((yb - yt) ** 2)))
        b_rmsle = float(np.sqrt(np.mean((np.log1p(yb) - np.log1p(yt)) ** 2)))
        b_unmet = float(np.maximum(0.0, yt - yb).sum())
        b_excess = float(np.maximum(0.0, yb - yt).sum())
        b_fill = float(np.minimum(yt, yb).sum() / actual_sum) if actual_sum > 0 else 0.0
        b_denom_s = np.abs(yt) + np.abs(yb)
        b_smape_arr = np.zeros_like(b_abs_err, dtype=float)
        np.divide(2.0 * b_abs_err, b_denom_s, out=b_smape_arr, where=b_denom_s > 0)
        b_smape = float(np.mean(b_smape_arr))
        b_within_15 = float(np.mean((b_abs_err[pos] / yt[pos]) <= 0.15)) if np.any(pos) else 0.0

        win_rate = float(np.mean(abs_err < b_abs_err))

        def _fva(base_val: float, mod_val: float) -> float | None:
            return round((base_val - mod_val) / base_val * 100.0, 2) if base_val > 0 else None

        out.update(
            {
                "baseline_wape": round(b_wape, 5),
                "baseline_wape_pct": round(b_wape * 100.0, 2),
                "baseline_accuracy_pct": round(max(0.0, 1.0 - b_wape) * 100.0, 2),
                "baseline_mae_units": round(b_mae, 2),
                "baseline_rmse_units": round(b_rmse, 2),
                "baseline_smape_pct": round(b_smape * 100.0, 2),
                "baseline_rmsle": round(b_rmsle, 5),
                "baseline_fill_rate_pct": round(b_fill * 100.0, 2),
                "baseline_unmet_demand_units": round(b_unmet, 1),
                "baseline_excess_units": round(b_excess, 1),
                "baseline_within_15_pct_rate": round(b_within_15 * 100.0, 2),
                # FVA (% reduction in error / risk vs simple baseline)
                "wape_reduction_pct": _fva(b_wape, wape),
                "mae_reduction_pct": _fva(b_mae, mae),
                "rmse_reduction_pct": _fva(b_rmse, rmse),
                "smape_reduction_pct": _fva(b_smape, smape),
                "rmsle_reduction_pct": _fva(b_rmsle, rmsle),
                "unmet_demand_saved_units": round(b_unmet - unmet_units, 1),
                "unmet_demand_reduction_pct": _fva(b_unmet, unmet_units),
                "excess_units_saved": round(b_excess - excess_units, 1),
                "excess_units_reduction_pct": _fva(b_excess, excess_units),
                "fill_rate_gain_pp": round((fill_rate - b_fill) * 100.0, 2),
                "within_15_gain_pp": round((within_15 - b_within_15) * 100.0, 2),
                "win_rate_vs_baseline_pct": round(win_rate * 100.0, 2),
            }
        )

    return out

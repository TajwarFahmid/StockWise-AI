"""Plotly chart builders for StockWise AI (accuracy, inventory risk, EDA, and TreeSHAP)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import MONTH_NAMES, WEEKDAY_NAMES

COLOR_ACCENT = "#0b7a75"   # Model forecast / positive lift
COLOR_ACTUAL = "#25405f"   # Actual sales / below-reference bar
COLOR_BASE = "#c58b1b"     # Simple baseline amber
COLOR_GOOD = "#15803d"
COLOR_BAD = "#b91c1c"
COLOR_GRID = "rgba(148, 163, 184, 0.25)"


def _apply_clean_layout(fig: go.Figure, height: int = 320, margin: dict | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=margin or dict(l=16, r=16, t=16, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=COLOR_GRID, zeroline=False)
    return fig


def chart_actual_vs_forecast(daily_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["sales"],
            name="Actual",
            mode="lines+markers",
            line=dict(color=COLOR_ACTUAL, width=2.8),
            marker=dict(size=6),
            hovertemplate="%{y:,.0f} units<extra>Actual</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["pred"],
            name="Forecast (StockWise AI)",
            mode="lines+markers",
            line=dict(color=COLOR_ACCENT, width=2.8, dash="dash"),
            marker=dict(size=6, symbol="diamond"),
            hovertemplate="%{y:,.0f} units<extra>StockWise AI</extra>",
        )
    )
    if "baseline" in daily_df.columns and daily_df["baseline"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["baseline"],
                name="Simple 3-Week Rule",
                mode="lines",
                line=dict(color=COLOR_BASE, width=2.1, dash="dot"),
                hovertemplate="%{y:,.0f} units<extra>Simple 3-Week Rule</extra>",
            )
        )
    _apply_clean_layout(fig, height=340)
    fig.update_yaxes(title_text="Units", rangemode="tozero")
    return fig


def chart_family_metric(fam_df: pd.DataFrame, metric_choice: str = "Forecast Accuracy (%)") -> go.Figure:
    """Horizontal bar chart of family performance on any easy-to-explain metric."""
    spec_map = {
        "Forecast Accuracy (%)": ("forecast_accuracy_pct", "baseline_accuracy_pct", "%", True, "Accuracy (%) — Higher Is Better"),
        "Direct Fill Rate (%)": ("fill_rate_pct", "baseline_fill_rate_pct", "%", True, "Direct Fill Rate (%) — Higher Is Better"),
        "Avg Daily Miss (MAE units)": ("mae_units", "baseline_mae_units", " u", False, "MAE (Units/Day) — Lower Is Better"),
        "Within ±15% Hit Rate (%)": ("within_15_pct_rate", "baseline_within_15_pct_rate", "%", True, "Within ±15% Hit Rate (%) — Higher Is Better"),
        "Error (WAPE %)": ("wape_pct", "baseline_wape_pct", "%", False, "WAPE (%) — Lower Is Better"),
    }
    col, base_col, suffix, higher_better, x_title = spec_map.get(
        metric_choice, spec_map["Forecast Accuracy (%)"]
    )
    plot_df = fam_df.sort_values(col, ascending=higher_better)  # Plotly draws bottom-to-top, so best appears at top

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=plot_df["family"],
            x=plot_df[col],
            orientation="h",
            name="StockWise AI",
            marker=dict(color=COLOR_ACCENT, line=dict(width=0)),
            text=[f"{v:,.1f}{suffix}" for v in plot_df[col]],
            textposition="outside",
            hovertemplate=f"<b>%{{y}}</b><br>StockWise AI: %{{x:,.1f}}{suffix}<extra></extra>",
        )
    )
    if base_col in plot_df.columns and plot_df[base_col].notna().any():
        fig.add_trace(
            go.Scatter(
                y=plot_df["family"],
                x=plot_df[base_col],
                mode="markers",
                name="Simple 3-Week Rule",
                marker=dict(symbol="line-ns-open", size=14, line=dict(color=COLOR_BASE, width=3.5)),
                hovertemplate=f"<b>%{{y}}</b><br>Simple Rule: %{{x:,.1f}}{suffix}<extra></extra>",
            )
        )
    _apply_clean_layout(fig, height=420, margin=dict(l=10, r=56, t=28, b=24))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text=x_title, showgrid=True, gridcolor=COLOR_GRID, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return fig


def chart_error_by_family(fam_df: pd.DataFrame) -> go.Figure:
    return chart_family_metric(fam_df, "Error (WAPE %)")


def chart_inventory_risk_comparison(kpis: dict[str, Any]) -> go.Figure:
    """Compare Shortage (Unmet Demand) and Surplus (Excess) units: StockWise AI vs Simple Baseline."""
    cats = ["Shortage Units<br>(Stockout Risk)", "Surplus Units<br>(Overstock / Waste Risk)"]
    model_vals = [kpis.get("unmet_demand_units", 0.0), kpis.get("excess_units", 0.0)]
    base_vals = [kpis.get("baseline_unmet_demand_units", 0.0), kpis.get("baseline_excess_units", 0.0)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=cats,
            y=base_vals,
            name="Simple 3-Week Rule",
            marker_color=COLOR_BASE,
            text=[f"{v:,.0f} u" for v in base_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Simple Rule: %{y:,.0f} units<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=cats,
            y=model_vals,
            name="StockWise AI",
            marker_color=COLOR_ACCENT,
            text=[f"{v:,.0f} u" for v in model_vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>StockWise AI: %{y:,.0f} units<extra></extra>",
        )
    )
    _apply_clean_layout(fig, height=340, margin=dict(l=16, r=16, t=28, b=24))
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(title_text="Total Units Over 16 Days (Lower Is Better)", rangemode="tozero")
    return fig


def chart_day_type_accuracy(dt_df: pd.DataFrame) -> go.Figure:
    """Compare Forecast Accuracy on Normal Weekdays, Weekends, Holidays, and Paydays vs Simple Rule."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=dt_df["segment"],
            y=dt_df["baseline_accuracy_pct"],
            name="Simple 3-Week Rule",
            marker_color=COLOR_BASE,
            text=[f"{v:.1f}%" for v in dt_df["baseline_accuracy_pct"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Simple Rule Accuracy: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=dt_df["segment"],
            y=dt_df["forecast_accuracy_pct"],
            name="StockWise AI",
            marker_color=COLOR_ACCENT,
            text=[f"{v:.1f}%" for v in dt_df["forecast_accuracy_pct"]],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>StockWise AI Accuracy: %{y:.1f}%<extra></extra>",
        )
    )
    _apply_clean_layout(fig, height=340, margin=dict(l=16, r=16, t=28, b=24))
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(title_text="Forecast Accuracy % (Higher Is Better)", range=[0, 105])
    return fig


def chart_weekday_pattern(wk_df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=wk_df["weekday"],
            y=wk_df["sales"],
            name="Actual",
            marker_color=COLOR_ACTUAL,
            hovertemplate="%{y:,.0f} units<extra>Actual</extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=wk_df["weekday"],
            y=wk_df["pred"],
            name="Forecast",
            marker_color=COLOR_ACCENT,
            hovertemplate="%{y:,.0f} units<extra>Forecast</extra>",
        )
    )
    _apply_clean_layout(fig, height=420, margin=dict(l=16, r=16, t=28, b=24))
    fig.update_layout(barmode="group")
    fig.update_yaxes(title_text="Total Units", rangemode="tozero")
    return fig


def chart_eda_trend(eda: dict[str, Any]) -> go.Figure:
    dates = eda["daily"]["dates"]
    vals = pd.Series(eda["daily"]["values"], dtype=float)
    roll28 = vals.rolling(28, min_periods=1).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=vals,
            name="Daily total",
            mode="lines",
            line=dict(color=COLOR_ACTUAL, width=1.4),
            opacity=0.65,
            hovertemplate="%{y:,.0f} units<extra>Daily total</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=roll28,
            name="28-day average",
            mode="lines",
            line=dict(color=COLOR_ACCENT, width=2.8),
            hovertemplate="%{y:,.0f} units<extra>28-day average</extra>",
        )
    )
    _apply_clean_layout(fig, height=320)
    fig.update_yaxes(title_text="Total Units", rangemode="tozero")
    return fig


def chart_eda_index_bars(labels: list[str], values: list[float], ref: float | None = 1.0) -> go.Figure:
    colors = [(COLOR_ACTUAL if (ref is not None and v < ref) else COLOR_ACCENT) for v in values]
    base_vals = [ref] * len(values) if ref is not None else [0.0] * len(values)
    heights = [v - b for v, b in zip(values, base_vals)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=heights,
            base=base_vals,
            marker_color=colors,
            text=[f"{v:.2f}" if ref is not None else f"{v:,.0f}" for v in values],
            textposition="outside",
            customdata=values,
            hovertemplate="<b>%{x}</b><br>Value: %{customdata:.3f}<extra></extra>"
            if ref is not None
            else "<b>%{x}</b><br>Avg daily units: %{customdata:,.0f}<extra></extra>",
            showlegend=False,
        )
    )
    if ref is not None:
        fig.add_hline(y=ref, line_dash="dash", line_color="#64748b", line_width=1.4)
        lo = min(ref, min(values))
        hi = max(ref, max(values))
        pad = (hi - lo) * 0.25 or 0.1
        fig.update_yaxes(range=[lo - pad, hi + pad])
    else:
        fig.update_yaxes(rangemode="tozero")
    _apply_clean_layout(fig, height=290, margin=dict(l=16, r=16, t=24, b=24))
    fig.update_layout(hovermode="closest")
    return fig


def chart_eda_family_totals(eda: dict[str, Any]) -> go.Figure:
    fam_rows = eda["family"]
    names = [r[0] for r in fam_rows]
    totals_m = [r[1] / 1e6 for r in fam_rows]
    fig = go.Figure(
        go.Bar(
            y=names,
            x=totals_m,
            orientation="h",
            marker_color=COLOR_ACCENT,
            text=[f"{v:.1f}M" for v in totals_m],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Total training units: %{x:.2f}M<extra></extra>",
        )
    )
    _apply_clean_layout(fig, height=370, margin=dict(l=10, r=42, t=12, b=20))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Million Units", showgrid=True, gridcolor=COLOR_GRID, rangemode="tozero")
    fig.update_yaxes(showgrid=False)
    return fig


def chart_shap_drivers(explanation: dict[str, Any], top_n: int = 12) -> go.Figure:
    """Diverging horizontal bar chart showing top TreeSHAP % lift drivers for a single prediction."""
    contribs = explanation["all_contributions"][:top_n]
    contribs_rev = list(reversed(contribs))

    labels = [f"{c['label']} ({c['value']})" for c in contribs_rev]
    lifts = [c["pct_lift"] for c in contribs_rev]
    units = [c["approx_unit_impact"] for c in contribs_rev]
    colors = [COLOR_ACCENT if v >= 0 else COLOR_BAD for v in lifts]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=lifts,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.1f}% ({u:+,.0f} u)" for v, u in zip(lifts, units)],
            textposition="outside",
            customdata=list(zip(units, [c["shap_log"] for c in contribs_rev])),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Multiplicative effect: %{x:+.2f}%<br>"
                "Approx. unit impact: %{customdata[0]:+,.1f} units<br>"
                "Exact log1p SHAP: %{customdata[1]:+.5f}<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_color="#64748b", line_width=1.4)
    _apply_clean_layout(fig, height=max(310, 30 * len(contribs_rev) + 60), margin=dict(l=12, r=110, t=16, b=28))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Feature Effect on Forecast (%)", showgrid=True, gridcolor=COLOR_GRID)
    fig.update_yaxes(showgrid=False)
    return fig


def chart_model_comparison_single_day(explanation: dict[str, Any]) -> go.Figure:
    names = ["Actual", "StockWise AI", "Simple Rule", "Basic AI", "OLS Linear"]
    vals = [
        explanation["actual_sales"],
        explanation["model_forecast"],
        explanation["simple_baseline"],
        explanation["lgbm_v1_forecast"],
        explanation["ols_forecast"],
    ]
    colors = [COLOR_ACTUAL, COLOR_ACCENT, COLOR_BASE, "#64748b", "#94a3b8"]
    fig = go.Figure(
        go.Bar(
            x=names,
            y=vals,
            marker_color=colors,
            text=[f"{v:,.0f}" for v in vals],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>%{y:,.1f} units<extra></extra>",
        )
    )
    _apply_clean_layout(fig, height=280, margin=dict(l=16, r=16, t=24, b=24))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title_text="Units", rangemode="tozero")
    return fig


def chart_global_shap_importance(metadata: dict[str, Any], top_n: int = 12) -> go.Figure:
    from src.config import FEATURE_LABELS

    shap_map = metadata.get("feature_importance_mean_abs_shap", {})
    items = list(shap_map.items())[:top_n]
    items.reverse()
    labels = [FEATURE_LABELS.get(k, k) for k, _ in items]
    vals = [v for _, v in items]
    pct_effects = [(np.exp(v) - 1.0) * 100.0 for v in vals]

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=pct_effects,
            orientation="h",
            marker_color=COLOR_ACCENT,
            text=[f"~{p:.1f}%" for p in pct_effects],
            textposition="outside",
            customdata=vals,
            hovertemplate="<b>%{y}</b><br>Typical impact: ~%{x:.1f}%<br>Mean |SHAP| (log1p): %{customdata:.4f}<extra></extra>",
        )
    )
    _apply_clean_layout(fig, height=370, margin=dict(l=10, r=52, t=12, b=24))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title_text="Typical Multiplicative Impact on Forecast (%)", showgrid=True, gridcolor=COLOR_GRID)
    fig.update_yaxes(showgrid=False)
    return fig

"""Build a redesigned 12-slide executive PowerPoint deck (15-minute presentation) for StockWise AI.

Design Template: Warm Editorial Consultancy (Alabaster Ivory, Deep Forest Emerald,
Terracotta Coral, Burnished Ochre, Charcoal; Georgia display headlines + Calibri body).
Highlights easy-to-explain retail & operational metrics (Forecast Accuracy, Direct Fill Rate,
Average Daily Miss, Shortage & Surplus Units Prevented, Within +-15% Hit Rate, Win Rate).

Run from project root:
    python -m presentation.build_deck
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analytics import StockwiseDataStore, load_datastore
from src.config import WEEKDAY_NAMES

OUT_DIR = PROJECT_ROOT / "presentation"
ASSETS_DIR = OUT_DIR / "assets"
PPTX_PATH = OUT_DIR / "StockWise_AI_Executive_Presentation.pptx"

# Brand-New Warm Editorial Palette (completely distinct from v1 dark-navy/teal template)
C_CREAM = RGBColor(0xFA, 0xF7, 0xF2)        # Slide canvas (warm ivory)
C_SAND = RGBColor(0xF1, 0xEC, 0xE1)         # Secondary warm panel
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)        # Clean card surface
C_CHARCOAL = RGBColor(0x1F, 0x24, 0x21)     # Deep editorial ink
C_MUTED = RGBColor(0x5C, 0x64, 0x5E)        # Muted warm slate
C_RULE = RGBColor(0xD8, 0xD1, 0xC5)         # Subtle hairline divider
C_EMERALD = RGBColor(0x1B, 0x43, 0x32)      # Primary deep forest green
C_EMERALD_MID = RGBColor(0x2D, 0x6A, 0x4F)  # Vibrant emerald accent
C_SAGE = RGBColor(0xE7, 0xF1, 0xEC)         # Soft emerald wash
C_CORAL = RGBColor(0xD9, 0x5D, 0x39)        # Terracotta coral (alerts / contrast)
C_CORAL_LIGHT = RGBColor(0xFC, 0xEE, 0xE9)  # Soft coral wash
C_OCHRE = RGBColor(0xC8, 0x8A, 0x1E)        # Burnished ochre (simple baseline)
C_OCHRE_LIGHT = RGBColor(0xFD, 0xF4, 0xDC)  # Soft ochre wash

HEX_CREAM = "#FAF7F2"
HEX_CHARCOAL = "#1F2421"
HEX_MUTED = "#5C645E"
HEX_EMERALD = "#1B4332"
HEX_EMERALD_MID = "#2D6A4F"
HEX_CORAL = "#D95D39"
HEX_OCHRE = "#C88A1E"
HEX_SAND_GRID = "#E6DFD3"

FONT_DISPLAY = "Georgia"
FONT_BODY = "Calibri"


# ------------------------------------------------------------------
# 1. Generate high-DPI editorial charts from real project metrics
# ------------------------------------------------------------------
def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#C9C1B4")
    ax.spines["bottom"].set_color("#C9C1B4")
    ax.tick_params(colors=HEX_MUTED, labelsize=9.8)
    ax.set_facecolor("white")


def generate_charts(store: StockwiseDataStore) -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Calibri", "DejaVu Sans", "Arial"]

    # 1. Slide 5: Shopper Demand Rhythms
    eda = store.eda
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 3.85), dpi=260, gridspec_kw={"width_ratios": [1.2, 1.0]})
    fig.patch.set_facecolor("white")

    wk = eda["weekday"]
    wk_pct = [(v - 1.0) * 100 for v in wk]
    cols_wk = [HEX_EMERALD_MID if v >= 0 else HEX_CORAL for v in wk_pct]
    b1 = ax1.bar(WEEKDAY_NAMES, wk_pct, color=cols_wk, width=0.58, zorder=3)
    ax1.axhline(0, color=HEX_CHARCOAL, linewidth=1.0, linestyle="--", zorder=2)
    ax1.grid(axis="y", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax1)
    ax1.set_title("Daily Demand vs. Typical Day (%)", fontsize=12, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax1.set_ylim(-24, 30)
    for bar, val in zip(b1, wk_pct):
        y_pos = val + 1.2 if val >= 0 else val - 3.2
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:+.0f}%",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9.8,
            fontweight="bold",
            color=HEX_EMERALD if val >= 0 else HEX_CORAL,
        )

    pv = eda["promo"]["values"]
    dv = eda["daytype"]["values"]
    dec_lift = (eda["month"][11] - 1.0) * 100
    wkend_lift = (((wk[5] + wk[6]) / 2.0) / (sum(wk[:5]) / 5.0) - 1.0) * 100
    promo_lift = (pv[-1] / pv[0] - 1.0) * 100
    hol_lift = (dv[1] / dv[0] - 1.0) * 100

    ev_labels = ["Holidays &\nEvents", "Heavy Promo\nDays (11+)", "Weekends vs.\nWeekdays", "December\nPeak Month"]
    ev_vals = [hol_lift, promo_lift, wkend_lift, dec_lift]
    b2 = ax2.barh(ev_labels, ev_vals, color=[HEX_OCHRE, HEX_EMERALD_MID, HEX_EMERALD_MID, HEX_EMERALD], height=0.52, zorder=3)
    ax2.grid(axis="x", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax2)
    ax2.set_title("Key Demand Surges Learned From 2+ Years", fontsize=12, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax2.set_xlim(0, max(ev_vals) * 1.28)
    for bar, val in zip(b2, ev_vals):
        ax2.text(val + 0.9, bar.get_y() + bar.get_height() / 2, f"+{val:.0f}%", va="center", ha="left", fontsize=10, fontweight="bold", color=HEX_CHARCOAL)

    plt.tight_layout(pad=1.6)
    p1 = ASSETS_DIR / "chart_eda_drivers.png"
    fig.savefig(p1, dpi=260, facecolor="white")
    plt.close(fig)
    paths["eda_drivers"] = p1

    # 2. Slide 6: Easy-to-Explain Model Comparison (Accuracy, Direct Fill Rate, Within +-15% Hit Rate + Avg Daily Miss)
    bench_map = {b["model"]: b for b in store.metadata["benchmarks"]}
    models_order = [
        ("Flat 28-Day Avg", "28-day rolling average (flat)", "#B6AEA1"),
        ("Simple 3-Wk Rule", "Weekday average (last 3 same weekdays)", HEX_OCHRE),
        ("Basic AI (No History)", "LightGBM v1 (no sales history)", "#6B8E7E"),
        ("StockWise AI", "LightGBM time-series", HEX_EMERALD),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.65), dpi=260, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(3)
    width = 0.19
    metric_names = ["Forecast\nAccuracy (%)", "Direct Fill\nRate (%)", "Within ±15%\nHit Rate (%)"]
    for idx, (short_lbl, key, col) in enumerate(models_order):
        bm = bench_map[key]
        vals = [bm["forecast_accuracy_pct"], bm["fill_rate_pct"], bm["within_15_pct_rate"]]
        offset = (idx - 1.5) * width
        bars = ax1.bar(x + offset, vals, width, label=short_lbl, color=col, zorder=3)
        if short_lbl in ("Simple 3-Wk Rule", "StockWise AI"):
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 1.4,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.6,
                    fontweight="bold",
                    color=HEX_EMERALD if short_lbl == "StockWise AI" else HEX_OCHRE,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names, fontsize=10, fontweight="bold", color=HEX_CHARCOAL)
    ax1.set_ylim(0, 124)
    ax1.grid(axis="y", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax1)
    ax1.set_title("Higher Is Better: Accuracy, Fill Rate & Reliability", fontsize=11.5, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.8)

    # Right panel: Average Daily Miss (MAE units) — lower is better
    m_lbls = [lbl for lbl, _, _ in models_order]
    mae_vals = [bench_map[key]["mae_units"] for _, key, _ in models_order]
    m_cols = [col for _, _, col in models_order]
    bars2 = ax2.barh(m_lbls, mae_vals, color=m_cols, height=0.54, zorder=3)
    ax2.grid(axis="x", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax2)
    ax2.set_title("Lower Is Better: Avg Daily Miss per Aisle (MAE)", fontsize=11.5, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax2.set_xlabel("Average Units Missed per Store-Aisle-Day", fontsize=9.2, color=HEX_MUTED)
    ax2.set_xlim(0, max(mae_vals) * 1.26)
    for bar, v in zip(bars2, mae_vals):
        ax2.text(
            v + 4.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:,.0f} u",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=HEX_EMERALD if v == mae_vals[-1] else HEX_CHARCOAL,
        )

    plt.tight_layout(pad=1.6)
    p2 = ASSETS_DIR / "chart_benchmark_and_trend.png"
    fig.savefig(p2, dpi=260, facecolor="white")
    plt.close(fig)
    paths["benchmark_metrics"] = p2

    # 3. Slide 7: Inventory Risk Prevented (Shortage & Surplus Units) + Accuracy by Day Type
    kpis = store.compute_kpis()
    dt_df = store.day_type_breakdown()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.7), dpi=260, gridspec_kw={"width_ratios": [1.0, 1.2]})
    fig.patch.set_facecolor("white")

    cats = ["Shortage Units\n(Stockout Risk)", "Surplus Units\n(Overstock / Waste)"]
    base_u = [kpis["baseline_unmet_demand_units"] / 1e3, kpis["baseline_excess_units"] / 1e3]
    mod_u = [kpis["unmet_demand_units"] / 1e3, kpis["excess_units"] / 1e3]
    ix = np.arange(2)
    bw = 0.34
    r1 = ax1.bar(ix - bw / 2, base_u, bw, label="Simple 3-Week Rule", color=HEX_OCHRE, zorder=3)
    r2 = ax1.bar(ix + bw / 2, mod_u, bw, label="StockWise AI", color=HEX_EMERALD, zorder=3)
    ax1.set_xticks(ix)
    ax1.set_xticklabels(cats, fontsize=10, fontweight="bold", color=HEX_CHARCOAL)
    ax1.set_ylabel("Thousands of Units (16-Day Window)", fontsize=9.5, color=HEX_MUTED)
    ax1.set_ylim(0, max(base_u) * 1.36)
    ax1.grid(axis="y", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax1)
    ax1.set_title("Inventory Risk Units (Lower Is Better)", fontsize=11.5, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    for bar, v in zip(r1, base_u):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:,.0f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=HEX_OCHRE)
    for bar, v in zip(r2, mod_u):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 22, f"{v:,.0f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=HEX_EMERALD)

    # Right: Accuracy by Day Type
    seg_short = [s.replace(" (Sat–Sun)", "").replace(" (15th / Month-End)", "") for s in dt_df["segment"]]
    ix2 = np.arange(len(seg_short))
    b_acc = dt_df["baseline_accuracy_pct"].to_numpy()
    m_acc = dt_df["forecast_accuracy_pct"].to_numpy()
    d1 = ax2.bar(ix2 - bw / 2, b_acc, bw, label="Simple 3-Week Rule", color=HEX_OCHRE, zorder=3)
    d2 = ax2.bar(ix2 + bw / 2, m_acc, bw, label="StockWise AI", color=HEX_EMERALD_MID, zorder=3)
    ax2.set_xticks(ix2)
    ax2.set_xticklabels(seg_short, fontsize=9.2, fontweight="bold", color=HEX_CHARCOAL)
    ax2.set_ylabel("Forecast Accuracy (%)", fontsize=9.5, color=HEX_MUTED)
    ax2.set_ylim(55, 102)
    ax2.grid(axis="y", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax2)
    ax2.set_title("Accuracy Across Day Types (Higher Is Better)", fontsize=11.5, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=9)
    for bar, v in zip(d1, b_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HEX_OCHRE)
    for bar, v in zip(d2, m_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=HEX_EMERALD)

    plt.tight_layout(pad=1.6)
    p3 = ASSETS_DIR / "chart_inventory_impact.png"
    fig.savefig(p3, dpi=260, facecolor="white")
    plt.close(fig)
    paths["inventory_impact"] = p3

    # 4. Slide 8: Holiday Case Study — Store 1 Beverages on Aug 11, 2017
    exp_aug11 = store.explain_prediction(1, "BEVERAGES", "2017-08-11")
    fig, ax = plt.subplots(figsize=(6.3, 3.85), dpi=260)
    fig.patch.set_facecolor("white")

    c_labels = ["Simple 3-Week\nRule", "StockWise AI\nForecast", "Actual\nSales"]
    c_vals = [exp_aug11["simple_baseline"], exp_aug11["model_forecast"], exp_aug11["actual_sales"]]
    c_cols = [HEX_OCHRE, HEX_EMERALD_MID, HEX_CHARCOAL]
    bars = ax.bar(c_labels, c_vals, color=c_cols, width=0.50, zorder=3)
    ax.grid(axis="y", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax)
    ax.set_title("Store 1 Beverages — Independence Day (Aug 11)", fontsize=12, fontweight="bold", color=HEX_CHARCOAL, pad=12)
    ax.set_ylabel("Units Sold / Forecasted", fontsize=10, color=HEX_MUTED)
    ax.set_ylim(0, max(c_vals) * 1.24)
    for bar, val in zip(bars, c_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 65, f"{val:,.0f} units", ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=HEX_CHARCOAL)

    saved = exp_aug11["error_saved_vs_baseline_units"]
    ax.annotate(
        f"~{saved:,.0f} fewer surplus\nunits over-ordered!",
        xy=(1, c_vals[1] + 240),
        xytext=(0.58, c_vals[0] * 0.88),
        fontsize=9.5,
        fontweight="bold",
        color=HEX_EMERALD,
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#E7F1EC", edgecolor=HEX_EMERALD_MID, linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color=HEX_EMERALD_MID, lw=1.6),
    )
    plt.tight_layout(pad=1.1)
    p4 = ASSETS_DIR / "chart_holiday_case_study.png"
    fig.savefig(p4, dpi=260, facecolor="white")
    plt.close(fig)
    paths["holiday_case"] = p4

    # 5. Slide 10: Plain-English Forecast Drivers (zero overlap)
    friendly_names = {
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
    top_pos = [c for c in exp_aug11["all_contributions"] if c["approx_unit_impact"] > 0][:3]
    top_neg = [c for c in exp_aug11["all_contributions"] if c["approx_unit_impact"] < 0][:3]
    picked = sorted(top_pos + top_neg, key=lambda c: c["approx_unit_impact"])

    g_labels = [friendly_names.get(c["feature"], c["label"]) for c in picked]
    g_vals = [c["approx_unit_impact"] for c in picked]
    g_cols = [HEX_CORAL if v < 0 else HEX_EMERALD_MID for v in g_vals]

    fig, ax = plt.subplots(figsize=(5.85, 3.25), dpi=260)
    fig.patch.set_facecolor("white")
    bars = ax.barh(g_labels, g_vals, color=g_cols, height=0.55, zorder=3)
    ax.axvline(0, color=HEX_CHARCOAL, linewidth=1.2, zorder=2)
    ax.grid(axis="x", color=HEX_SAND_GRID, linewidth=0.9, zorder=0)
    _style_ax(ax)
    ax.set_title("Plain-English Drivers Behind Store 1's Forecast", fontsize=11, fontweight="bold", color=HEX_CHARCOAL, pad=10)
    ax.set_xlabel("Approximate Impact on Forecast (Units)", fontsize=9.5, color=HEX_MUTED)
    max_abs = max(abs(v) for v in g_vals) or 100.0
    pad_l = max(abs(min(g_vals)) * 1.95, max_abs * 0.78)
    pad_r = max(abs(max(g_vals)) * 1.44, max_abs * 0.45)
    ax.set_xlim(-pad_l, pad_r)
    span = pad_l + pad_r
    for bar, val in zip(bars, g_vals):
        if val >= 0:
            ax.text(val + span * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:+,.0f} u", va="center", ha="left", fontsize=9.2, fontweight="bold", color=HEX_EMERALD)
        else:
            ax.text(val - span * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:+,.0f} u", va="center", ha="right", fontsize=9.2, fontweight="bold", color=HEX_CORAL)

    plt.tight_layout(pad=1.0)
    p5 = ASSETS_DIR / "chart_explain_drivers.png"
    fig.savefig(p5, dpi=260, facecolor="white")
    plt.close(fig)
    paths["explain_drivers"] = p5

    return paths


# ------------------------------------------------------------------
# 2. Editorial Slide Helpers
# ------------------------------------------------------------------
def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_box(slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None, radius: bool = False):
    stype = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(stype, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(1.0)
    else:
        shp.line.fill.background()
    if radius:
        try:
            shp.adjustments[0] = 0.05
        except Exception:
            pass
    return shp


def add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float = 13.5,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = C_CHARCOAL,
    font_name: str = FONT_BODY,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 13.2,
    dot_color: RGBColor = C_CORAL,
    space_after: float = 8.5,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18

        r_dot = p.add_run()
        r_dot.text = "▪  "
        r_dot.font.name = FONT_BODY
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = dot_color

        if lead:
            r_l = p.add_run()
            r_l.text = lead + " "
            r_l.font.name = FONT_BODY
            r_l.font.size = Pt(font_size)
            r_l.font.bold = True
            r_l.font.color.rgb = C_CHARCOAL

        r_b = p.add_run()
        r_b.text = body
        r_b.font.name = FONT_BODY
        r_b.font.size = Pt(font_size)
        r_b.font.color.rgb = C_MUTED
    return tb


def add_editorial_header(slide, section_num: str, section_name: str, title: str, subtitle: str) -> None:
    set_bg(slide, C_CREAM)
    # Minimal left vertical forest emerald accent bar (editorial style)
    add_box(slide, 0, 0, 0.14, 7.5, C_EMERALD)
    # Section kicker in Terracotta
    add_text(
        slide,
        0.65,
        0.28,
        8.0,
        0.28,
        f"{section_num}  /  {section_name.upper()}",
        font_size=10,
        bold=True,
        color=C_CORAL,
        font_name=FONT_BODY,
    )
    add_text(
        slide,
        0.65,
        0.54,
        12.0,
        0.52,
        title,
        font_size=23.5,
        bold=True,
        color=C_CHARCOAL,
        font_name=FONT_DISPLAY,
    )
    add_text(slide, 0.65, 1.07, 12.0, 0.34, subtitle, font_size=12.8, color=C_MUTED, font_name=FONT_BODY)
    # Crisp editorial rule under header
    add_box(slide, 0.65, 1.44, 12.03, 0.02, C_RULE)


def add_editorial_footer(slide, num: int, total: int = 12, dark: bool = False) -> None:
    col = RGBColor(0xB7, 0xCC, 0xC1) if dark else C_MUTED
    if not dark:
        add_box(slide, 0.65, 6.98, 12.03, 0.012, C_RULE)
    add_text(slide, 0.65, 7.04, 8.0, 0.28, "STOCKWISE AI  ·  EXPLAINABLE GROCERY DEMAND FORECASTING", font_size=8.8, color=col)
    add_text(slide, 11.4, 7.04, 1.28, 0.28, f"{num:02d} / {total:02d}", font_size=9.5, bold=True, color=col, align=PP_ALIGN.RIGHT)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------
# 3. Assemble All 12 Slides (New Warm Editorial Template)
# ------------------------------------------------------------------
def build_presentation() -> Path:
    store = load_datastore()
    charts = generate_charts(store)
    kpis = store.compute_kpis()
    exp_aug11 = store.explain_prediction(1, "BEVERAGES", "2017-08-11")
    restock_s1 = store.compute_restock_table(store_nbr=1, days_to_cover=7, service_level="90%", stock_on_hand_days=2.0)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total = 12

    # ==================================================================
    # SLIDE 1 — WARM EDITORIAL SPLIT COVER (~0:45)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_CREAM)

    # Right architectural color-block panel (Forest Emerald + Terracotta bar)
    add_box(s1, 8.65, 0, 4.683, 7.5, C_EMERALD)
    add_box(s1, 8.53, 0, 0.12, 7.5, C_CORAL)

    # Left typography block
    add_text(s1, 0.85, 1.05, 7.2, 0.32, "EXECUTIVE BRIEFING  ·  15-MINUTE OVERVIEW", font_size=10.5, bold=True, color=C_CORAL)
    add_box(slide=s1, left=0.85, top=1.45, width=1.1, height=0.05, fill_color=C_EMERALD)

    add_text(s1, 0.85, 1.72, 7.4, 1.15, "StockWise AI", font_size=46, bold=True, color=C_CHARCOAL, font_name=FONT_DISPLAY)
    add_text(
        s1,
        0.85,
        2.78,
        7.3,
        1.25,
        "Fewer Empty Shelves.\nLess Spoiled Food.\nEvery Forecast Explained.",
        font_size=24,
        bold=False,
        color=C_EMERALD_MID,
        font_name=FONT_DISPLAY,
    )
    add_text(
        s1,
        0.85,
        4.45,
        7.2,
        0.95,
        "An interactive grocery demand forecasting dashboard and plain-English AI assistant tested across 53 stores and 14 everyday grocery categories.",
        font_size=14.5,
        color=C_MUTED,
    )
    add_box(s1, 0.85, 5.85, 7.1, 0.015, C_RULE)
    add_text(s1, 0.85, 6.02, 7.1, 0.45, "The Problem  ·  Why It Matters  ·  Real Business Metrics  ·  AI Agent  ·  Future Vision", font_size=11, bold=True, color=C_MUTED)

    # Right Emerald Stat Stack
    add_text(s1, 9.15, 1.05, 3.7, 0.35, "PROVEN IMPACT AT A GLANCE", font_size=10.5, bold=True, color=RGBColor(0xF6, 0xB8, 0x9E))
    cover_stats = [
        (f"{kpis['forecast_accuracy_pct']:.1f}%", "Overall Forecast Accuracy", f"Up from {kpis['baseline_accuracy_pct']:.1f}% with simple store rules"),
        (f"{kpis['fill_rate_pct']:.1f}%", "Direct Demand Fulfilled", "Met directly before adding any safety stock"),
        (f"{(kpis['unmet_demand_saved_units'] + kpis['excess_units_saved'])/1e3:,.0f}k", "Fewer Mis-Ordered Units", "Combined shortage & surplus units prevented in 16 days"),
        (f"{kpis['win_rate_vs_baseline_pct']:.0f}%", "Head-to-Head Win Rate", "Beats the simple 3-week rule on 6 out of 10 aisle-days"),
    ]
    for idx, (num, head, sub) in enumerate(cover_stats):
        y = 1.62 + idx * 1.30
        add_text(s1, 9.15, y, 3.7, 0.50, num, font_size=28, bold=True, color=C_WHITE, font_name=FONT_DISPLAY)
        add_text(s1, 9.15, y + 0.50, 3.7, 0.28, head, font_size=12, bold=True, color=RGBColor(0xD8, 0xF3, 0xDC))
        add_text(s1, 9.15, y + 0.76, 3.7, 0.42, sub, font_size=10, color=RGBColor(0xA3, 0xC4, 0xB5))

    add_editorial_footer(s1, 1, total)
    set_notes(
        s1,
        "[TIME: 0:45]\n"
        "• Welcome! Think of the last time you found an empty milk shelf on a busy Sunday—or saw bins of discounted produce about to expire on Monday.\n"
        "• StockWise AI tackles that exact daily grocery challenge: predicting what each store and aisle will sell over the next 16 days, converting that into clear order recommendations, and letting managers ask 'Why?' in plain English.\n"
        "• Over the next 15 minutes we'll cover the problem, why it matters, real business results in plain-English metrics (like Fill Rate and Shortage Units Prevented), how our AI Assistant works, and where this leads in the future.",
    )

    # ==================================================================
    # SLIDE 2 — THE PROBLEM (~1:30)
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    add_editorial_header(
        s2,
        "01",
        "The Problem",
        "Every Day, Grocery Managers Walk a Costly Tightrope",
        "Ordering across dozens of perishable aisles means guessing wrong in either direction directly hurts shoppers or profits.",
    )

    # Left: Terracotta Card — Under-Ordering
    add_box(s2, 0.65, 1.72, 5.82, 3.65, C_WHITE, C_RULE)
    add_box(s2, 0.65, 1.72, 5.82, 0.48, C_CORAL)
    add_text(s2, 0.88, 1.80, 5.35, 0.34, "TOO LITTLE STOCK  →  EMPTY SHELVES (STOCKOUTS)", font_size=11.5, bold=True, color=C_WHITE)
    add_bullets(
        s2,
        0.88,
        2.38,
        5.35,
        2.80,
        [
            ("Immediate lost sales:", "When staples like beverages, bread, or eggs run out, shoppers leave empty-handed."),
            ("Long-term shopper churn:", "Repeated stockouts push loyal families toward competing supermarkets."),
            ("Firefighting operations:", "Store teams burn hours placing rush orders instead of serving customers."),
        ],
        dot_color=C_CORAL,
    )

    # Right: Ochre Card — Over-Ordering
    add_box(s2, 6.86, 1.72, 5.82, 3.65, C_WHITE, C_RULE)
    add_box(s2, 6.86, 1.72, 5.82, 0.48, C_OCHRE)
    add_text(s2, 7.09, 1.80, 5.35, 0.34, "TOO MUCH STOCK  →  SPOILED FOOD & MARKDOWNS", font_size=11.5, bold=True, color=C_WHITE)
    add_bullets(
        s2,
        7.09,
        2.38,
        5.35,
        2.80,
        [
            ("Short shelf lives:", "Produce, dairy, bakery, and meats spoil in days—turning surplus directly into landfill."),
            ("Eroded margins:", "Emergency clearance discounts cut straight into already razor-thin grocery profits."),
            ("Tied-up cash & space:", "Crowded backrooms slow down deliveries and freeze working capital."),
        ],
        dot_color=C_OCHRE,
    )

    # Bottom Sand Callout Strip
    add_box(s2, 0.65, 5.62, 12.03, 1.15, C_SAND, C_RULE)
    add_box(s2, 0.65, 5.62, 0.12, 1.15, C_EMERALD)
    add_text(s2, 0.98, 5.76, 11.4, 0.30, "WHY SIMPLE STORE RULES BREAK DOWN", font_size=10.5, bold=True, color=C_EMERALD)
    add_text(
        s2,
        0.98,
        6.08,
        11.4,
        0.60,
        "Traditional rules—like ordering the average of the last three Fridays—cannot adapt when a national holiday, payday, weekend surge, or major promotion shifts shopper traffic overnight.",
        font_size=13.2,
        color=C_CHARCOAL,
    )
    add_editorial_footer(s2, 2, total)
    set_notes(
        s2,
        "[TIME: 1:30]\n"
        "• Grocery ordering is a daily tightrope: order too little and shelves go empty; order too much and fresh food spoils.\n"
        "• Traditional rules of thumb—like averaging the last three Fridays—look purely backward at a narrow slice of the calendar and get blindsided by holidays, paydays, and promotions.\n"
        "TRANSITION: Why is fixing this worth prioritizing now?",
    )

    # ==================================================================
    # SLIDE 3 — WHY IT MATTERS (~1:15)
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    add_editorial_header(
        s3,
        "02",
        "Why It Matters",
        "In 1–3% Margin Retail, Accuracy Protects Both Profit and Planet",
        "Smarter daily ordering creates measurable value across customer experience, food sustainability, and store-team productivity.",
    )

    cards3 = [
        ("01", "Protect Customer Loyalty", C_EMERALD, "Keep everyday essentials—milk, bread, produce, beverages—in stock during peak weekends and paydays so shoppers complete their full basket."),
        ("02", "Cut Preventable Food Waste", C_CORAL, "Perishable aisles represent the biggest spoilage risk. Preventing over-ordering before trucks roll protects margins and keeps edible food out of landfills."),
        ("03", "Empower Store Managers", C_OCHRE, "Store managers don't have time to decode complex spreadsheets. Clear order plans plus plain-English explanations turn hours of guesswork into minutes of confident review."),
    ]
    for idx, (num, head, col, body) in enumerate(cards3):
        x = 0.65 + idx * 4.10
        add_box(s3, x, 1.78, 3.83, 3.85, C_WHITE, C_RULE)
        add_text(s3, x + 0.28, 1.98, 1.0, 0.60, num, font_size=30, bold=True, color=col, font_name=FONT_DISPLAY)
        add_box(s3, x + 0.28, 2.66, 0.70, 0.04, col)
        add_text(s3, x + 0.28, 2.84, 3.28, 0.55, head, font_size=16.5, bold=True, color=C_CHARCOAL, font_name=FONT_DISPLAY)
        add_text(s3, x + 0.28, 3.52, 3.28, 1.90, body, font_size=13, color=C_MUTED)

    add_box(s3, 0.65, 5.88, 12.03, 0.88, C_SAGE, C_EMERALD_MID)
    add_text(
        s3,
        0.95,
        6.03,
        11.4,
        0.58,
        "Key insight: Even a 5-point jump in forecast accuracy across 53 stores prevents hundreds of thousands of mis-ordered units every two weeks.",
        font_size=13.5,
        bold=True,
        color=C_EMERALD,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_editorial_footer(s3, 3, total)
    set_notes(
        s3,
        "[TIME: 1:15]\n"
        "• Supermarkets operate on razor-thin 1% to 3% net margins.\n"
        "• That means preventing both stockouts and spoilage isn't a small optimization—it directly moves the needle on customer retention, profitability, and food-waste sustainability.\n"
        "TRANSITION: Let's look at how StockWise AI solves this in four straightforward steps.",
    )

    # ==================================================================
    # SLIDE 4 — OUR SOLUTION (~1:15)
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    add_editorial_header(
        s4,
        "03",
        "The Solution",
        "StockWise AI: Four Steps From Raw Sales to Confident Orders",
        "Designed to be accurate enough for chain-wide planning and clear enough for every store manager to trust.",
    )

    flow = [
        ("STEP 01", "Learn Store Rhythms", "Studies 2+ years of sales across 53 stores & 14 daily grocery aisles—capturing weekends, holidays, paydays, and promotions.", C_EMERALD),
        ("STEP 02", "Forecast 16 Days Ahead", "Predicts daily demand for every store and aisle using only information genuinely available ahead of time.", C_EMERALD_MID),
        ("STEP 03", "Build Order Plans", "Converts forecasts into manager-ready order quantities using adjustable coverage days, in-stock targets (80%–99%), and stock on hand.", C_OCHRE),
        ("STEP 04", "Explain & Simulate", "Pairs an interactive dashboard with a plain-English AI assistant that explains 'Why?' and runs live 'What-If' tests.", C_CORAL),
    ]
    for idx, (tag, head, body, col) in enumerate(flow):
        y = 1.72 + idx * 1.24
        # Left colored step pill
        add_box(s4, 0.65, y, 1.55, 1.04, col)
        add_text(s4, 0.65, y, 1.55, 1.04, tag, font_size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE)
        # Right white description card
        add_box(s4, 2.20, y, 10.48, 1.04, C_WHITE, C_RULE)
        add_text(s4, 2.48, y + 0.14, 3.10, 0.76, head, font_size=15.5, bold=True, color=C_CHARCOAL, font_name=FONT_DISPLAY, valign=MSO_ANCHOR.MIDDLE)
        add_box(s4, 5.65, y + 0.22, 0.015, 0.60, C_RULE)
        add_text(s4, 5.90, y + 0.14, 6.55, 0.76, body, font_size=12.8, color=C_MUTED, valign=MSO_ANCHOR.MIDDLE)

    add_editorial_footer(s4, 4, total)
    set_notes(
        s4,
        "[TIME: 1:15]\n"
        "• Here is the complete StockWise AI workflow in four clear steps:\n"
        "  1. Learn how real shoppers behave over 2+ years across 53 stores and 14 core grocery categories.\n"
        "  2. Forecast 16 days ahead without any data leakage.\n"
        "  3. Translate forecasts into practical order quantities with safety cushions.\n"
        "  4. Let managers question any prediction in plain English or simulate 'What-If' promotions.\n"
        "TRANSITION: First, let's see the real shopper rhythms our system discovered in the store data.",
    )

    # ==================================================================
    # SLIDE 5 — SHOPPER RHYTHMS (EDA) (~1:15)
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    add_editorial_header(
        s5,
        "04",
        "Shopper Insights",
        "Predictable Demand Swings That Flat Averages Completely Miss",
        "Analysis of 2+ years of store history (Jun 2015 – Jul 2017) across 53 Favorita supermarkets.",
    )

    add_box(s5, 0.65, 1.66, 12.03, 4.18, C_WHITE, C_RULE)
    s5.shapes.add_picture(str(charts["eda_drivers"]), Inches(0.85), Inches(1.78), width=Inches(11.63))

    notes5 = [
        ("Weekend Surge (+30%)", "Saturday & Sunday volume jumps 30% above weekdays; Thursday is the quietest day (−16%).", C_EMERALD),
        ("Holidays & Promos (+9–11%)", "National/local holidays and heavy promo days create sharp swings—varying sharply by store neighborhood.", C_CORAL),
        ("December Peak (+34%)", "Holiday-season grocery traffic rises a full third above a typical month.", C_OCHRE),
    ]
    for idx, (h, b, col) in enumerate(notes5):
        x = 0.65 + idx * 4.10
        add_box(s5, x, 5.98, 3.83, 0.88, C_WHITE, C_RULE)
        add_box(s5, x, 5.98, 0.08, 0.88, col)
        add_text(s5, x + 0.20, 6.04, 3.50, 0.28, h, font_size=11.5, bold=True, color=col)
        add_text(s5, x + 0.20, 6.32, 3.50, 0.48, b, font_size=10, color=C_MUTED)

    add_editorial_footer(s5, 5, total)
    set_notes(
        s5,
        "[TIME: 1:15]\n"
        "• Real grocery demand is anything but flat.\n"
        "• Weekends surge 30% above Monday through Friday; December climbs 34% above average; heavy promotion days and holidays create large spikes—and as we'll see shortly, downtown office-district stores can drop sharply on holidays.\n"
        "TRANSITION: Now let's see how well StockWise AI predicts these swings—measured in plain-English business metrics.",
    )

    # ==================================================================
    # SLIDE 6 — PROVEN RESULTS IN EASY-TO-EXPLAIN METRICS (~1:30)
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    add_editorial_header(
        s6,
        "05",
        "Proven Results",
        f"{kpis['forecast_accuracy_pct']:.1f}% Accuracy, {kpis['fill_rate_pct']:.1f}% Direct Fill Rate, and 31% Smaller Daily Misses",
        "Evaluated on 11,872 unseen store-aisle-days across all 53 stores using practical, easy-to-explain retail metrics.",
    )

    # Top 4-metric executive strip
    m6 = [
        (f"{kpis['forecast_accuracy_pct']:.1f}%", "Forecast Accuracy", f"Simple rule: {kpis['baseline_accuracy_pct']:.1f}%", C_EMERALD),
        (f"{kpis['fill_rate_pct']:.1f}%", "Direct Fill Rate", f"Demand met before safety stock (+{kpis['fill_rate_gain_pp']:.1f} pp)", C_EMERALD_MID),
        (f"{kpis['mae_units']:,.0f} units", "Avg Daily Miss / Aisle", f"Down 31% from {kpis['baseline_mae_units']:,.0f} u simple rule", C_CORAL),
        (f"{kpis['within_15_pct_rate']:.1f}%", "Within ±15% Hit Rate", f"Up from {kpis['baseline_within_15_pct_rate']:.1f}% (+{kpis['within_15_gain_pp']:.1f} pp)", C_OCHRE),
    ]
    for idx, (val, head, sub, col) in enumerate(m6):
        x = 0.65 + idx * 3.06
        add_box(s6, x, 1.64, 2.86, 1.28, C_WHITE, C_RULE)
        add_box(s6, x, 1.64, 2.86, 0.08, col)
        add_text(s6, x + 0.18, 1.80, 2.52, 0.44, val, font_size=24, bold=True, color=col, font_name=FONT_DISPLAY)
        add_text(s6, x + 0.18, 2.26, 2.52, 0.25, head, font_size=11.5, bold=True, color=C_CHARCOAL)
        add_text(s6, x + 0.18, 2.50, 2.52, 0.36, sub, font_size=9.5, color=C_MUTED)

    add_box(s6, 0.65, 3.06, 12.03, 3.80, C_WHITE, C_RULE)
    s6.shapes.add_picture(str(charts["benchmark_metrics"]), Inches(0.85), Inches(3.15), width=Inches(11.63))

    add_editorial_footer(s6, 6, total)
    set_notes(
        s6,
        "[TIME: 1:30]\n"
        "• Instead of abstract math jargon, here is how StockWise AI performs in plain retail terms:\n"
        "  - Forecast Accuracy rises from 82.3% (simple 3-week rule) to 87.8%.\n"
        "  - Direct Fill Rate—the share of shopper demand covered before adding any safety stock—jumps to 94.8%.\n"
        "  - Average Daily Miss per aisle drops 31%, from 185 units down to 128 units.\n"
        "  - And 60.5% of all aisle-days land within ±15% of actual sales, up from 48.5% with the simple rule.\n"
        "• On top of that, StockWise AI explains 96.7% of daily sales variation (R² = 0.967) and wins head-to-head on 60%+ of all aisle-days.\n"
        "TRANSITION: What do those accuracy gains actually mean in terms of prevented stockouts and prevented waste?",
    )

    # ==================================================================
    # SLIDE 7 — REAL INVENTORY RISK PREVENTED & DAY-TYPE RESILIENCE (~1:30)
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    add_editorial_header(
        s7,
        "06",
        "Operational Impact",
        f"Prevented {kpis['unmet_demand_saved_units']/1e3:,.0f}k Shortage Units & {kpis['excess_units_saved']/1e3:,.0f}k Surplus Units in 16 Days",
        "StockWise AI cuts BOTH stockout exposure and overstock waste simultaneously—especially on holidays and weekends.",
    )

    add_box(s7, 0.65, 1.66, 12.03, 3.88, C_WHITE, C_RULE)
    s7.shapes.add_picture(str(charts["inventory_impact"]), Inches(0.85), Inches(1.75), width=Inches(11.63))

    # Bottom 3 operational takeaway tiles
    imp_tiles = [
        (f"−{kpis['unmet_demand_reduction_pct']:.0f}% Shortage Units", f"Cut unmet demand from {kpis['baseline_unmet_demand_units']/1e3:,.0f}k to {kpis['unmet_demand_units']/1e3:,.0f}k units—protecting shelf availability.", C_CORAL),
        (f"−{kpis['excess_units_reduction_pct']:.0f}% Surplus Units", f"Cut over-ordered units from {kpis['baseline_excess_units']/1e3:,.0f}k to {kpis['excess_units']/1e3:,.0f}k units—directly reducing waste.", C_EMERALD),
        ("Biggest Lift on Holidays", "Traditional rules fail hardest on holidays & weekends; StockWise AI adapts automatically to calendar shifts.", C_OCHRE),
    ]
    for idx, (h, b, col) in enumerate(imp_tiles):
        x = 0.65 + idx * 4.10
        add_box(s7, x, 5.72, 3.83, 1.12, C_WHITE, C_RULE)
        add_box(s7, x, 5.72, 3.83, 0.08, col)
        add_text(s7, x + 0.20, 5.88, 3.45, 0.30, h, font_size=13, bold=True, color=col, font_name=FONT_DISPLAY)
        add_text(s7, x + 0.20, 6.20, 3.45, 0.56, b, font_size=10.5, color=C_MUTED)

    add_editorial_footer(s7, 7, total)
    set_notes(
        s7,
        "[TIME: 1:30]\n"
        "• Here is the operational payoff translated directly into units on the shelf.\n"
        "• Left chart: Over just 16 days across 53 stores, StockWise AI cut shortage (unmet demand) units by 36% AND cut surplus (overstock/waste) units by 27%—saving over 680,000 mis-ordered units compared to the simple 3-week rule.\n"
        "• Right chart: Notice how StockWise AI outperforms across every day type—normal weekdays, weekends, paydays, and especially holidays.\n"
        "TRANSITION: Let's zoom in on one exact holiday aisle to see how dramatic that difference looks in real life.",
    )

    # ==================================================================
    # SLIDE 8 — REAL HOLIDAY CASE STUDY (~1:15)
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    add_editorial_header(
        s8,
        "07",
        "Case Study",
        f"Holiday Spotlight: Preventing {exp_aug11['error_saved_vs_baseline_units']:,.0f} Surplus Units in One Aisle",
        "Store 1 (downtown Quito) · Beverages aisle · Friday, August 11 (Ecuador Independence Day holiday).",
    )

    add_box(s8, 0.65, 1.68, 6.65, 5.05, C_WHITE, C_RULE)
    s8.shapes.add_picture(str(charts["holiday_case"]), Inches(0.82), Inches(2.05), width=Inches(6.30))

    # Right 3 editorial callout cards
    story_cards = [
        ("WHAT THE SIMPLE RULE MISSED", C_OCHRE, C_OCHRE_LIGHT, f"It blindly averaged the past three Fridays and called for {exp_aug11['simple_baseline']:,.0f} units—ignoring that Aug 11 was a national holiday when office commuters stayed home."),
        ("HOW STOCKWISE AI RESPONDED", C_EMERALD, C_SAGE, f"It combined the holiday calendar with Store 1's neighborhood pattern and dropped the forecast to {exp_aug11['model_forecast']:,.0f} units—right next to actual sales of {exp_aug11['actual_sales']:,.0f}."),
        ("CHAIN-WIDE TAKEAWAY", C_CORAL, C_CORAL_LIGHT, f"That single forecast prevented ~{exp_aug11['error_saved_vs_baseline_units']:,.0f} surplus units in ONE aisle of ONE store. Now multiply that across 53 stores and perishable categories like Produce and Dairy."),
    ]
    for idx, (tag, col, bg_c, body) in enumerate(story_cards):
        y = 1.68 + idx * 1.74
        add_box(s8, 7.55, y, 5.13, 1.56, bg_c, col)
        add_text(s8, 7.80, y + 0.16, 4.65, 0.28, tag, font_size=10, bold=True, color=col)
        add_text(s8, 7.80, y + 0.46, 4.65, 0.98, body, font_size=12.3, color=C_CHARCOAL)

    add_editorial_footer(s8, 8, total)
    set_notes(
        s8,
        "[TIME: 1:15]\n"
        "• On Friday, August 11—Ecuador's Independence Day—Store 1 in downtown Quito saw beverage sales drop to 1,006 units because commuters were off work.\n"
        "• The simple 3-week Friday average blindly ordered 2,654 units. StockWise AI forecast 1,246 units—preventing over 1,400 surplus units in one aisle on one day.\n"
        "TRANSITION: Now let's see how store managers use these forecasts day-to-day in our interactive dashboard.",
    )

    # ==================================================================
    # SLIDE 9 — INTERACTIVE DASHBOARD FOR MANAGERS (~1:15)
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    add_editorial_header(
        s9,
        "08",
        "Manager Experience",
        "Interactive Dashboard: Turning Forecasts Into Reviewable Orders",
        "Built in Streamlit so store managers can filter any store, adjust simple business sliders, and export an order plan in seconds.",
    )

    # Left panel: Simple business controls
    add_box(s9, 0.65, 1.68, 4.40, 5.05, C_WHITE, C_RULE)
    add_text(s9, 0.90, 1.88, 3.9, 0.38, "Four Simple Manager Levers", font_size=15.5, bold=True, color=C_EMERALD, font_name=FONT_DISPLAY)
    add_bullets(
        s9,
        0.90,
        2.36,
        3.9,
        3.25,
        [
            ("Store & Aisle Filter:", "Inspect chain-wide rollups or drill into any of 53 stores and 14 aisles."),
            ("Days to Cover (1–16):", "Match each store's actual delivery schedule."),
            ("Target In-Stock Rate:", "Choose 80%, 90%, 95%, or 99% to balance waste vs. shelf availability."),
            ("Current Stock on Hand:", "Automatically deducts on-hand inventory and flags 'Low stock' aisles."),
        ],
        font_size=12.3,
        dot_color=C_EMERALD_MID,
    )
    add_box(s9, 0.90, 5.78, 3.90, 0.74, C_SAGE, C_EMERALD_MID)
    add_text(s9, 1.05, 5.86, 3.60, 0.58, "Humans stay in control: every number is reviewable advice—never blind autopilot.", font_size=11, bold=True, color=C_EMERALD)

    # Right panel: Real Store 1 Order Table
    add_box(s9, 5.30, 1.68, 7.38, 5.05, C_WHITE, C_RULE)
    add_text(s9, 5.56, 1.88, 6.85, 0.36, "Live Example — Store 1 Recommended Orders (Next 7 Days)", font_size=15, bold=True, color=C_CHARCOAL, font_name=FONT_DISPLAY)
    add_text(s9, 5.56, 2.22, 6.85, 0.28, "90% target in-stock rate · 2 days current stock on hand · 1-click CSV download", font_size=10.5, color=C_MUTED)

    top_rows = restock_s1.head(7)
    tbl_shape = s9.shapes.add_table(len(top_rows) + 1, 5, Inches(5.56), Inches(2.62), Inches(6.86), Inches(3.25))
    tbl = tbl_shape.table
    for i, w in enumerate([2.10, 1.20, 1.18, 1.25, 1.13]):
        tbl.columns[i].width = Inches(w)

    headers = ["Product Aisle", "7-Day Demand", "Safety Cushion", "Order Qty", "Status"]
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_EMERALD
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT if ci < 4 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT_BODY
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for ri, (_, row) in enumerate(top_rows.iterrows(), start=1):
        vals = [str(row["family"]), f"{int(row['forecast_demand']):,}", f"{int(row['safety_stock']):,}", f"{int(row['order_quantity']):,}", str(row["status"])]
        bg_r = C_WHITE if ri % 2 == 1 else C_CREAM
        for ci, v in enumerate(vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_CORAL_LIGHT if (ci == 4 and v == "Low stock") else bg_r
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT if ci < 4 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = v
            r.font.name = FONT_BODY
            r.font.size = Pt(10.5)
            r.font.bold = ci in (0, 3, 4)
            r.font.color.rgb = C_CORAL if (ci == 4 and v == "Low stock") else C_EMERALD if ci == 3 else C_CHARCOAL

    add_text(s9, 5.56, 6.08, 6.85, 0.48, "Formula:  Forecast Demand  +  Safety Cushion  −  Stock on Hand  =  Recommended Order Quantity", font_size=10.5, bold=True, color=C_MUTED)
    add_editorial_footer(s9, 9, total)
    set_notes(
        s9,
        "[TIME: 1:15]\n"
        "• The Streamlit dashboard puts everything at a store manager's fingertips in four tabs: Forecast & Metrics, Explore Data, Explain & What-If, and AI Agent.\n"
        "• Managers choose their store, delivery window, target in-stock level, and current stock on hand—and immediately get a clean, exportable order plan.\n"
        "TRANSITION: And whenever a manager asks 'Wait—why is this number so high or low?', they don't have to guess—they ask our AI Assistant.",
    )

    # ==================================================================
    # SLIDE 10 — EXPLAINABLE AI AGENT & LIVE WHAT-IF (~1:30)
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    add_editorial_header(
        s10,
        "09",
        "Explainable AI Agent",
        "Ask \"Why?\" in Plain English—And Test \"What If?\" Before Ordering",
        "Our AI assistant translates the forecasting engine into clear business answers and NEVER guesses or fabricates numbers.",
    )

    # Left: Dialogue panel
    add_box(s10, 0.65, 1.68, 5.72, 5.05, C_WHITE, C_RULE)
    add_text(s10, 0.90, 1.88, 5.2, 0.34, "Interactive Store Assistant (With Audit Trail)", font_size=14.5, bold=True, color=C_EMERALD, font_name=FONT_DISPLAY)

    add_box(s10, 1.35, 2.34, 4.78, 0.54, C_EMERALD, radius=True)
    add_text(s10, 1.50, 2.42, 4.48, 0.38, "Manager: \"Why did Store 1 Beverages drop on Aug 11?\"", font_size=11.3, bold=True, color=C_WHITE)

    add_box(s10, 0.90, 3.00, 4.98, 1.36, C_SAGE, C_EMERALD_MID, radius=True)
    add_text(
        s10,
        1.06,
        3.08,
        4.68,
        1.20,
        f"StockWise AI: Aug 11 was Ecuador's Independence Day holiday. Store 1 is in downtown Quito where holiday foot traffic drops—bringing the forecast to {exp_aug11['model_forecast']:,.0f} units (vs. {exp_aug11['simple_baseline']:,.0f} from a simple weekly rule).",
        font_size=11.2,
        color=C_CHARCOAL,
    )

    add_box(s10, 1.35, 4.50, 4.78, 0.54, C_EMERALD, radius=True)
    add_text(s10, 1.50, 4.58, 4.48, 0.38, "Manager: \"What if we promote 20 items that Friday?\"", font_size=11.3, bold=True, color=C_WHITE)

    add_box(s10, 0.90, 5.16, 4.98, 0.96, C_CORAL_LIGHT, C_CORAL, radius=True)
    add_text(
        s10,
        1.06,
        5.24,
        4.68,
        0.82,
        "StockWise AI: Runs the live forecasting model with 20 promo items and returns the exact projected unit shift—backed by an expandable audit log of every calculation.",
        font_size=11.2,
        color=C_CHARCOAL,
    )
    add_text(s10, 0.90, 6.26, 5.2, 0.32, "Works out-of-the-box with zero API key, or connects to Gemini / OpenAI.", font_size=10.5, bold=True, color=C_CORAL)

    # Right: Plain-English Driver Chart + Architecture Pill
    add_box(s10, 6.62, 1.68, 6.06, 5.05, C_WHITE, C_RULE)
    s10.shapes.add_picture(str(charts["explain_drivers"]), Inches(6.72), Inches(1.82), width=Inches(5.85))

    add_box(s10, 6.86, 5.24, 5.58, 1.28, C_SAND, C_RULE)
    add_text(s10, 7.06, 5.34, 5.2, 0.28, "HOW THE AI AGENT STAYS ACCURATE", font_size=10, bold=True, color=C_EMERALD)
    add_bullets(
        s10,
        7.06,
        5.64,
        5.2,
        0.84,
        [
            ("Zero invented math:", "9 audited Python tools compute every fill rate, driver, and reorder."),
            ("Full transparency:", "Every answer displays the exact tool calls & numbers behind it."),
        ],
        font_size=10.8,
        dot_color=C_EMERALD_MID,
        space_after=4,
    )
    add_editorial_footer(s10, 10, total)
    set_notes(
        s10,
        "[TIME: 1:30]\n"
        "• Many AI projects fail because store teams don't trust a 'black box.'\n"
        "• StockWise AI puts an interactive assistant right next to the numbers: managers ask plain-English questions, see a visual chart of what pushed demand up or down in units, and run live 'What-If' simulations before changing promotions.\n"
        "• Crucially, the AI assistant never guesses math—it calls audited Python tools and shows its work.\n"
        "TRANSITION: Finally, let's look at our honest current guardrails and where this technology leads next.",
    )

    # ==================================================================
    # SLIDE 11 — GUARDRAILS & FUTURE IMPLICATIONS (~1:15)
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    add_editorial_header(
        s11,
        "10",
        "Future Implications",
        "Responsible Today—Built to Scale Across Connected Retail Tomorrow",
        "Honest boundaries keep today's pilot safe while unlocking major long-term impact for retail operations and sustainability.",
    )

    # Top strip: Honest Today Guardrails
    add_box(s11, 0.65, 1.64, 12.03, 1.12, C_SAND, C_RULE)
    add_text(s11, 0.88, 1.74, 11.5, 0.26, "HONEST GUARDRAILS TODAY", font_size=10, bold=True, color=C_CORAL)
    add_text(
        s11,
        0.88,
        2.02,
        11.5,
        0.64,
        "• Category-level forecasts (14 aisles, not individual barcodes yet)    • Simulated stock-on-hand sliders until linked to live POS/ERP    • Human-approved orders only    • 100% deterministic math",
        font_size=12,
        color=C_CHARCOAL,
    )

    # Bottom 3 Future Horizons
    horizons = [
        ("NEAR-TERM · 0–6 MONTHS", "Connect Live Store Operations", C_EMERALD, [
            ("Live POS & inventory feeds:", "Replace manual stock sliders with automatic nightly shelf counts."),
            ("Morning risk briefings:", "Automated daily alerts on top stockout and holiday-shift aisles."),
            ("5–10 Store A/B pilot:", "Verify real dollar savings in lost sales and perishable shrink."),
        ]),
        ("MID-TERM · 6–18 MONTHS", "Deeper Retail Intelligence", C_EMERALD_MID, [
            ("SKU / barcode forecasting:", "Expand from aisle totals down to high-velocity individual items."),
            ("Weather & local events:", "Capture heatwaves, storms, and neighborhood festivals."),
            ("Shelf-life optimization:", "Factor product expiration directly into fresh-food order sizes."),
        ]),
        ("LONG-TERM · 18+ MONTHS", "Industry & Sustainability Scale", C_CORAL, [
            ("Community waste reduction:", "Preventing over-ordering upstream cuts landfill food waste & emissions."),
            ("Supplier synchronization:", "Share 16-day rolling demand forecasts with distributors to smooth trucking."),
            ("Cross-industry blueprint:", "Transfers directly to pharmacies, restaurants, and hospital supply rooms."),
        ]),
    ]
    for idx, (tag, head, col, pts) in enumerate(horizons):
        x = 0.65 + idx * 4.10
        add_box(s11, x, 2.98, 3.83, 3.82, C_WHITE, C_RULE)
        add_box(s11, x, 2.98, 3.83, 0.44, col)
        add_text(s11, x + 0.20, 3.05, 3.45, 0.30, tag, font_size=10, bold=True, color=C_WHITE)
        add_text(s11, x + 0.20, 3.55, 3.45, 0.46, head, font_size=14.8, bold=True, color=C_CHARCOAL, font_name=FONT_DISPLAY)
        add_bullets(s11, x + 0.20, 4.10, 3.45, 2.55, pts, font_size=11.8, dot_color=col, space_after=8)

    add_editorial_footer(s11, 11, total)
    set_notes(
        s11,
        "[TIME: 1:15]\n"
        "• We are transparent about today's scope: category-level forecasts, simulated stock sliders, and human-approved orders.\n"
        "• Looking ahead, connecting live POS inventory, adding weather and SKU-level shelf-life tracking, and sharing forecasts with suppliers turns a store-level tool into a cleaner, greener supply chain—with a blueprint that applies equally to pharmacies, restaurants, and healthcare supplies.\n"
        "TRANSITION: Let's wrap up with three takeaways before opening for questions and a live demo.",
    )

    # ==================================================================
    # SLIDE 12 — CLOSING & LIVE DEMO (~0:45)
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, C_EMERALD)
    add_box(s12, 0, 0, 13.333, 0.12, C_CORAL)

    add_text(s12, 0.85, 0.72, 11.6, 0.32, "KEY TAKEAWAYS", font_size=11, bold=True, color=RGBColor(0xF6, 0xB8, 0x9E))
    add_text(
        s12,
        0.85,
        1.10,
        11.6,
        0.72,
        "Better Forecasts. Clearer Explanations. Smarter Grocery Stores.",
        font_size=28,
        bold=True,
        color=C_WHITE,
        font_name=FONT_DISPLAY,
    )

    closing_cards = [
        ("The Problem Solved", "Replaces blind weekly rules that trigger empty shelves on busy days and spoiled perishables on holidays.", C_CORAL),
        ("The Proven Result", f"{kpis['forecast_accuracy_pct']:.1f}% accuracy, {kpis['fill_rate_pct']:.1f}% direct fill rate, and {(kpis['unmet_demand_saved_units']+kpis['excess_units_saved'])/1e3:,.0f}k fewer mis-ordered units across 53 stores in 16 days.", C_OCHRE),
        ("The Explainable Edge", "Managers don't trust black boxes—StockWise AI explains every prediction in plain English and tests 'What-If' plans live.", RGBColor(0x74, 0xC6, 0x9D)),
    ]
    for idx, (head, desc, col) in enumerate(closing_cards):
        x = 0.85 + idx * 3.96
        add_box(s12, x, 2.22, 3.70, 2.70, RGBColor(0x23, 0x53, 0x3E), border_color=RGBColor(0x3B, 0x7A, 0x5D))
        add_box(s12, x, 2.22, 3.70, 0.09, col)
        add_text(s12, x + 0.24, 2.48, 3.22, 0.42, head, font_size=16.5, bold=True, color=C_WHITE, font_name=FONT_DISPLAY)
        add_text(s12, x + 0.24, 3.04, 3.22, 1.72, desc, font_size=13, color=RGBColor(0xD8, 0xF3, 0xDC))

    add_box(s12, 0.85, 5.34, 11.63, 1.25, C_CREAM)
    add_box(s12, 0.85, 5.34, 0.14, 1.25, C_CORAL)
    add_text(s12, 1.22, 5.52, 10.9, 0.42, "Thank You  —  Questions & Live Dashboard Demo", font_size=20, bold=True, color=C_CHARCOAL, font_name=FONT_DISPLAY)
    add_text(
        s12,
        1.22,
        5.98,
        10.9,
        0.42,
        "GitHub: github.com/TajwarFahmid/StockWise-AI   ·   Ask us to inspect any store, holiday, or live 'What-If' promotion right now!",
        font_size=12.5,
        color=C_EMERALD_MID,
        bold=True,
    )

    add_editorial_footer(s12, 12, total, dark=True)
    set_notes(
        s12,
        "[TIME: 0:45 + Q&A / Live Demo]\n"
        "• Three takeaways to remember: the tightrope between stockouts and waste, 87.8% accuracy / 94.8% direct fill rate saving 680,000+ mis-ordered units in 16 days, and an explainable AI assistant that earns real manager trust.\n"
        "• Thank you! I'd love to take questions or switch over to our live Streamlit dashboard to test any store or promotion scenario together.",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_PATH))
    print(f"Saved redesigned presentation: {PPTX_PATH} ({len(prs.slides)} slides, {PPTX_PATH.stat().st_size:,} bytes)")
    return PPTX_PATH


if __name__ == "__main__":
    build_presentation()

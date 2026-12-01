"""Build a bespoke Swiss Modernist / Editorial 12-slide PowerPoint deck for StockWise AI.

Design System (intentionally breaks generic AI slide templates):
- Typography: Franklin Gothic Demi / Heavy (headlines), Franklin Gothic Book (body),
  Bahnschrift SemiBold (large tabular numbers) — native Windows editorial fonts.
- Color Scheme: Pure Paper White (#FFFFFF), Obsidian Black (#111111),
  Swiss Cobalt Blue (#0047AB), Signal Vermilion (#E63946), Platinum Gray (#F4F4F5).
- Visual Grammar: Zero rounded-rectangle card grids, zero colored 8px top bars,
  zero pill badges. Uses open typographic grids, crisp hairline rules, varied slide
  compositions (full-black cover, 50/50 split, left-rail Economist KPIs, mid-deck
  dark contrast slide, booktabs table, editorial Q&A interview, full-Cobalt closer).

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

# Swiss Modernist High-Contrast Palette
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BLACK = RGBColor(0x11, 0x11, 0x11)        # Obsidian ink & hero cover
C_CHARCOAL = RGBColor(0x26, 0x26, 0x26)     # Secondary dark ink
C_GRAY = RGBColor(0x59, 0x59, 0x59)         # Body muted ink
C_LIGHT_GRAY = RGBColor(0xA3, 0xA3, 0xA3)   # Subtle metadata / axis
C_PLATINUM = RGBColor(0xF4, 0xF4, 0xF5)     # Clean neutral split surface
C_RULE = RGBColor(0xD4, 0xD4, 0xD8)         # Hairline divider
C_COBALT = RGBColor(0x00, 0x47, 0xAB)       # Primary Swiss Cobalt Blue
C_COBALT_SOFT = RGBColor(0xEA, 0xF1, 0xFB)  # Subtle cobalt tint
C_VERMILION = RGBColor(0xE6, 0x39, 0x46)    # Signal Vermilion Red (problems / baseline risk)
C_VERMILION_SOFT = RGBColor(0xFD, 0xEC, 0xEE)

HEX_BLACK = "#111111"
HEX_GRAY = "#595959"
HEX_MID_GRAY = "#9CA3AF"
HEX_COBALT = "#0047AB"
HEX_COBALT_LIGHT = "#5C8AD6"
HEX_VERMILION = "#E63946"
HEX_GRID = "#E5E7EB"

FONT_HEAVY = "Franklin Gothic Heavy"
FONT_HEAD = "Franklin Gothic Demi"
FONT_BODY = "Franklin Gothic Book"
FONT_NUM = "Bahnschrift SemiBold"


# ------------------------------------------------------------------
# 1. Generate Crisp Swiss-Style High-DPI Charts
# ------------------------------------------------------------------
def _style_swiss_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#111111")
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_color("#111111")
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(colors=HEX_GRAY, labelsize=9.5, length=3)
    ax.set_facecolor("white")


def generate_charts(store: StockwiseDataStore) -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Chart 1 (Slide 5): Weekday swings + Top Demand Surges
    eda = store.eda
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 3.95), dpi=260, gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.patch.set_facecolor("white")

    wk = eda["weekday"]
    wk_pct = [(v - 1.0) * 100 for v in wk]
    cols_wk = [HEX_COBALT if v >= 0 else HEX_BLACK for v in wk_pct]
    b1 = ax1.bar(WEEKDAY_NAMES, wk_pct, color=cols_wk, width=0.52, zorder=3)
    ax1.axhline(0, color=HEX_BLACK, linewidth=1.1, zorder=2)
    ax1.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax1)
    ax1.set_title("DAILY DEMAND VS. TYPICAL DAY (%)", fontsize=10.5, fontweight="bold", color=HEX_BLACK, loc="left", pad=12)
    ax1.set_ylim(-24, 30)
    for bar, val in zip(b1, wk_pct):
        y_pos = val + 1.3 if val >= 0 else val - 3.3
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:+.0f}%",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=HEX_COBALT if val >= 0 else HEX_BLACK,
        )

    pv = eda["promo"]["values"]
    dv = eda["daytype"]["values"]
    dec_lift = (eda["month"][11] - 1.0) * 100
    wkend_lift = (((wk[5] + wk[6]) / 2.0) / (sum(wk[:5]) / 5.0) - 1.0) * 100
    promo_lift = (pv[-1] / pv[0] - 1.0) * 100
    hol_lift = (dv[1] / dv[0] - 1.0) * 100

    ev_labels = ["Holidays &\nEvents", "Heavy Promo\nDays (11+)", "Weekends vs.\nWeekdays", "December\nSeason Peak"]
    ev_vals = [hol_lift, promo_lift, wkend_lift, dec_lift]
    b2 = ax2.barh(ev_labels, ev_vals, color=[HEX_VERMILION, HEX_COBALT_LIGHT, HEX_COBALT, HEX_BLACK], height=0.48, zorder=3)
    ax2.grid(axis="x", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax2)
    ax2.set_title("BIGGEST HISTORICAL DEMAND SURGES", fontsize=10.5, fontweight="bold", color=HEX_BLACK, loc="left", pad=12)
    ax2.set_xlim(0, max(ev_vals) * 1.28)
    for bar, val in zip(b2, ev_vals):
        ax2.text(val + 0.9, bar.get_y() + bar.get_height() / 2, f"+{val:.0f}%", va="center", ha="left", fontsize=9.8, fontweight="bold", color=HEX_BLACK)

    plt.tight_layout(pad=1.7)
    p1 = ASSETS_DIR / "chart_eda_drivers.png"
    fig.savefig(p1, dpi=260, facecolor="white")
    plt.close(fig)
    paths["eda_drivers"] = p1

    # Chart 2 (Slide 6): Compact right-panel comparison (Accuracy, Fill Rate, Hit Rate + MAE)
    bench_map = {b["model"]: b for b in store.metadata["benchmarks"]}
    models_order = [
        ("Flat 28-Day Avg", "28-day rolling average (flat)", "#D4D4D8"),
        ("Simple 3-Wk Rule", "Weekday average (last 3 same weekdays)", HEX_VERMILION),
        ("Basic AI", "LightGBM v1 (no sales history)", "#737373"),
        ("StockWise AI", "LightGBM time-series", HEX_COBALT),
    ]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.15), dpi=260, gridspec_kw={"height_ratios": [1.15, 1.0]})
    fig.patch.set_facecolor("white")

    x = np.arange(3)
    width = 0.19
    metric_names = ["Forecast Accuracy (%)", "Direct Fill Rate (%)", "Within ±15% Hit Rate (%)"]
    for idx, (short_lbl, key, col) in enumerate(models_order):
        bm = bench_map[key]
        vals = [bm["forecast_accuracy_pct"], bm["fill_rate_pct"], bm["within_15_pct_rate"]]
        offset = (idx - 1.5) * width
        bars = ax1.bar(x + offset, vals, width, label=short_lbl, color=col, zorder=3)
        if short_lbl in ("Simple 3-Wk Rule", "StockWise AI"):
            for bar, v in zip(bars, vals):
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 1.8,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    fontweight="bold",
                    color=HEX_COBALT if short_lbl == "StockWise AI" else HEX_VERMILION,
                )

    ax1.set_xticks(x)
    ax1.set_xticklabels(metric_names, fontsize=9.8, fontweight="bold", color=HEX_BLACK)
    ax1.set_ylim(0, 124)
    ax1.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax1)
    ax1.set_title("HIGHER IS BETTER — ACCURACY, FILL RATE & RELIABILITY", fontsize=10, fontweight="bold", color=HEX_BLACK, loc="left", pad=8)
    ax1.legend(frameon=False, loc="upper center", ncol=4, fontsize=8.4)

    m_lbls = [lbl for lbl, _, _ in models_order]
    mae_vals = [bench_map[key]["mae_units"] for _, key, _ in models_order]
    m_cols = [col for _, _, col in models_order]
    bars2 = ax2.barh(m_lbls, mae_vals, color=m_cols, height=0.52, zorder=3)
    ax2.grid(axis="x", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax2)
    ax2.set_title("LOWER IS BETTER — AVERAGE DAILY MISS PER AISLE (MAE UNITS)", fontsize=10, fontweight="bold", color=HEX_BLACK, loc="left", pad=8)
    ax2.set_xlim(0, max(mae_vals) * 1.24)
    for bar, v in zip(bars2, mae_vals):
        ax2.text(
            v + 4.5,
            bar.get_y() + bar.get_height() / 2,
            f"{v:,.0f} units",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color=HEX_COBALT if v == mae_vals[-1] else HEX_BLACK,
        )

    plt.tight_layout(pad=1.4)
    p2 = ASSETS_DIR / "chart_benchmark_and_trend.png"
    fig.savefig(p2, dpi=260, facecolor="white")
    plt.close(fig)
    paths["benchmark_metrics"] = p2

    # Chart 3 (Slide 7): Inventory Risk Units + Day-Type Accuracy (sized for right side of dark-left split)
    kpis = store.compute_kpis()
    dt_df = store.day_type_breakdown()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.2, 5.4), dpi=260)
    fig.patch.set_facecolor("white")

    cats = ["Shortage Units (Stockout Risk)", "Surplus Units (Overstock / Waste)"]
    base_u = [kpis["baseline_unmet_demand_units"] / 1e3, kpis["baseline_excess_units"] / 1e3]
    mod_u = [kpis["unmet_demand_units"] / 1e3, kpis["excess_units"] / 1e3]
    ix = np.arange(2)
    bw = 0.30
    r1 = ax1.bar(ix - bw / 2, base_u, bw, label="Simple 3-Week Rule", color=HEX_VERMILION, zorder=3)
    r2 = ax1.bar(ix + bw / 2, mod_u, bw, label="StockWise AI", color=HEX_COBALT, zorder=3)
    ax1.set_xticks(ix)
    ax1.set_xticklabels(cats, fontsize=9.8, fontweight="bold", color=HEX_BLACK)
    ax1.set_ylabel("Thousands of Units", fontsize=9, color=HEX_GRAY)
    ax1.set_ylim(0, max(base_u) * 1.38)
    ax1.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax1)
    ax1.set_title("INVENTORY RISK UNITS OVER 16 DAYS (LOWER IS BETTER)", fontsize=10, fontweight="bold", color=HEX_BLACK, loc="left", pad=8)
    ax1.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.8)
    for bar, v in zip(r1, base_u):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 24, f"{v:,.0f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=HEX_VERMILION)
    for bar, v in zip(r2, mod_u):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 24, f"{v:,.0f}k", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=HEX_COBALT)

    seg_short = [s.replace(" (Sat–Sun)", "").replace(" (15th / Month-End)", "") for s in dt_df["segment"]]
    ix2 = np.arange(len(seg_short))
    b_acc = dt_df["baseline_accuracy_pct"].to_numpy()
    m_acc = dt_df["forecast_accuracy_pct"].to_numpy()
    d1 = ax2.bar(ix2 - bw / 2, b_acc, bw, label="Simple 3-Week Rule", color=HEX_VERMILION, zorder=3)
    d2 = ax2.bar(ix2 + bw / 2, m_acc, bw, label="StockWise AI", color=HEX_COBALT, zorder=3)
    ax2.set_xticks(ix2)
    ax2.set_xticklabels(seg_short, fontsize=9.3, fontweight="bold", color=HEX_BLACK)
    ax2.set_ylabel("Accuracy (%)", fontsize=9, color=HEX_GRAY)
    ax2.set_ylim(55, 102)
    ax2.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax2)
    ax2.set_title("FORECAST ACCURACY BY DAY TYPE (HIGHER IS BETTER)", fontsize=10, fontweight="bold", color=HEX_BLACK, loc="left", pad=8)
    ax2.legend(frameon=False, loc="upper center", ncol=2, fontsize=8.8)
    for bar, v in zip(d1, b_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_VERMILION)
    for bar, v in zip(d2, m_acc):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.0f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=HEX_COBALT)

    plt.tight_layout(pad=1.5)
    p3 = ASSETS_DIR / "chart_inventory_impact.png"
    fig.savefig(p3, dpi=260, facecolor="white")
    plt.close(fig)
    paths["inventory_impact"] = p3

    # Chart 4 (Slide 8): Holiday Case Study — Store 1 Beverages on Aug 11
    exp_aug11 = store.explain_prediction(1, "BEVERAGES", "2017-08-11")
    fig, ax = plt.subplots(figsize=(6.7, 4.35), dpi=260)
    fig.patch.set_facecolor("white")

    c_labels = ["Simple 3-Week\nRule", "StockWise AI\nForecast", "Actual\nSales"]
    c_vals = [exp_aug11["simple_baseline"], exp_aug11["model_forecast"], exp_aug11["actual_sales"]]
    c_cols = [HEX_VERMILION, HEX_COBALT, HEX_BLACK]
    bars = ax.bar(c_labels, c_vals, color=c_cols, width=0.46, zorder=3)
    ax.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax)
    ax.set_title("STORE 1 BEVERAGES — INDEPENDENCE DAY (AUG 11)", fontsize=11, fontweight="bold", color=HEX_BLACK, loc="left", pad=12)
    ax.set_ylabel("Units", fontsize=9.8, color=HEX_GRAY)
    ax.set_ylim(0, max(c_vals) * 1.24)
    for bar, val in zip(bars, c_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 65, f"{val:,.0f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=HEX_BLACK)

    saved = exp_aug11["error_saved_vs_baseline_units"]
    ax.annotate(
        f"−{saved:,.0f} surplus units\nprevented in one aisle",
        xy=(1, c_vals[1] + 240),
        xytext=(0.72, c_vals[0] * 0.88),
        fontsize=9.5,
        fontweight="bold",
        color=HEX_COBALT,
        bbox=dict(boxstyle="square,pad=0.45", facecolor="#EAF1FB", edgecolor=HEX_COBALT, linewidth=1.2),
        arrowprops=dict(arrowstyle="->", color=HEX_COBALT, lw=1.6),
    )
    plt.tight_layout(pad=1.1)
    p4 = ASSETS_DIR / "chart_holiday_case_study.png"
    fig.savefig(p4, dpi=260, facecolor="white")
    plt.close(fig)
    paths["holiday_case"] = p4

    # Chart 5 (Slide 10): Plain-English Forecast Drivers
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
    g_cols = [HEX_VERMILION if v < 0 else HEX_COBALT for v in g_vals]

    fig, ax = plt.subplots(figsize=(6.0, 3.45), dpi=260)
    fig.patch.set_facecolor("white")
    bars = ax.barh(g_labels, g_vals, color=g_cols, height=0.52, zorder=3)
    ax.axvline(0, color=HEX_BLACK, linewidth=1.2, zorder=2)
    ax.grid(axis="x", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_swiss_ax(ax)
    ax.set_title("TOP DRIVERS — STORE 1 BEVERAGES (AUG 11)", fontsize=10.5, fontweight="bold", color=HEX_BLACK, loc="left", pad=10)
    ax.set_xlabel("Approximate Impact on Forecast (Units)", fontsize=9.2, color=HEX_GRAY)
    max_abs = max(abs(v) for v in g_vals) or 100.0
    pad_l = max(abs(min(g_vals)) * 1.95, max_abs * 0.78)
    pad_r = max(abs(max(g_vals)) * 1.44, max_abs * 0.45)
    ax.set_xlim(-pad_l, pad_r)
    span = pad_l + pad_r
    for bar, val in zip(bars, g_vals):
        if val >= 0:
            ax.text(val + span * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:+,.0f} u", va="center", ha="left", fontsize=9.2, fontweight="bold", color=HEX_COBALT)
        else:
            ax.text(val - span * 0.02, bar.get_y() + bar.get_height() / 2, f"{val:+,.0f} u", va="center", ha="right", fontsize=9.2, fontweight="bold", color=HEX_VERMILION)

    plt.tight_layout(pad=1.0)
    p5 = ASSETS_DIR / "chart_explain_drivers.png"
    fig.savefig(p5, dpi=260, facecolor="white")
    plt.close(fig)
    paths["explain_drivers"] = p5

    return paths


# ------------------------------------------------------------------
# 2. Swiss Typographic Primitives (Zero rounded AI cards!)
# ------------------------------------------------------------------
def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(0.9)
    else:
        shp.line.fill.background()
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
    color: RGBColor = C_BLACK,
    font_name: str = FONT_BODY,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = font_name
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_swiss_list(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 13.0,
    marker_color: RGBColor = C_COBALT,
    lead_color: RGBColor = C_BLACK,
    body_color: RGBColor = C_GRAY,
    space_after: float = 10,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.18

        r_m = p.add_run()
        r_m.text = "—  "
        r_m.font.name = FONT_HEAD
        r_m.font.size = Pt(font_size)
        r_m.font.color.rgb = marker_color

        if lead:
            r_l = p.add_run()
            r_l.text = lead + " "
            r_l.font.name = FONT_HEAD
            r_l.font.size = Pt(font_size)
            r_l.font.color.rgb = lead_color

        r_b = p.add_run()
        r_b.text = body
        r_b.font.name = FONT_BODY
        r_b.font.size = Pt(font_size)
        r_b.font.color.rgb = body_color
    return tb


def add_swiss_header(slide, kicker: str, title: str, subtitle: str) -> None:
    set_bg(slide, C_WHITE)
    # Crisp thin black rule across top margin + short cobalt accent segment
    add_rect(slide, 0.70, 0.34, 11.93, 0.022, C_BLACK)
    add_rect(slide, 0.70, 0.34, 1.35, 0.055, C_COBALT)
    add_text(slide, 0.70, 0.45, 7.0, 0.25, kicker.upper(), font_size=9.5, color=C_COBALT, font_name=FONT_HEAD)
    add_text(slide, 0.70, 0.70, 11.93, 0.50, title, font_size=24.5, color=C_BLACK, font_name=FONT_HEAD)
    add_text(slide, 0.70, 1.22, 11.93, 0.32, subtitle, font_size=12.5, color=C_GRAY, font_name=FONT_BODY)
    add_rect(slide, 0.70, 1.60, 11.93, 0.012, C_RULE)


def add_swiss_footer(slide, num: int, total: int = 12, on_dark: bool = False) -> None:
    col = RGBColor(0xA3, 0xA3, 0xA3) if on_dark else C_LIGHT_GRAY
    add_text(slide, 0.70, 7.04, 8.0, 0.26, "STOCKWISE AI  /  GROCERY DEMAND FORECASTING", font_size=8.5, color=col, font_name=FONT_HEAD)
    add_text(slide, 11.3, 7.04, 1.33, 0.26, f"{num:02d} — {total:02d}", font_size=9, color=col, font_name=FONT_NUM, align=PP_ALIGN.RIGHT)


def set_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# ------------------------------------------------------------------
# 3. Assemble All 12 Slides (Varied Swiss Modernist Compositions)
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
    # SLIDE 1 — OBSIDIAN SWISS KEYNOTE COVER (~0:45)
    # ==================================================================
    s1 = prs.slides.add_slide(blank)
    set_bg(s1, C_BLACK)

    # Stark architectural Cobalt horizontal stripe at top & vertical accent
    add_rect(s1, 0.75, 0.72, 1.45, 0.09, C_COBALT)
    add_text(s1, 0.75, 0.96, 9.0, 0.32, "EXECUTIVE BRIEFING   /   15-MINUTE PRESENTATION", font_size=10.5, color=C_LIGHT_GRAY, font_name=FONT_HEAD)

    add_text(s1, 0.75, 1.55, 11.8, 1.35, "STOCKWISE AI", font_size=62, color=C_WHITE, font_name=FONT_HEAVY)
    add_text(
        s1,
        0.75,
        2.95,
        10.5,
        0.95,
        "Smarter grocery inventory through explainable demand forecasting.",
        font_size=24,
        color=RGBColor(0xD4, 0xD4, 0xD8),
        font_name=FONT_BODY,
    )

    # Bottom hairline + 4-column Swiss ticker bar (no cards!)
    add_rect(s1, 0.75, 4.72, 11.83, 0.018, RGBColor(0x3F, 0x3F, 0x46))
    ticker = [
        (f"{kpis['forecast_accuracy_pct']:.1f}%", "FORECAST ACCURACY", f"Up from {kpis['baseline_accuracy_pct']:.1f}% simple rule", C_COBALT_SOFT),
        (f"{kpis['fill_rate_pct']:.1f}%", "DIRECT FILL RATE", "Met before safety stock", C_WHITE),
        (f"{(kpis['unmet_demand_saved_units']+kpis['excess_units_saved'])/1e3:,.0f}k", "MIS-ORDERED UNITS SAVED", "Shortage + surplus in 16 days", C_WHITE),
        (f"{kpis['win_rate_vs_baseline_pct']:.0f}%", "HEAD-TO-HEAD WIN RATE", "Across 53 stores · 14 aisles", C_VERMILION),
    ]
    for idx, (num, lbl, sub, col) in enumerate(ticker):
        x = 0.75 + idx * 3.02
        if idx > 0:
            add_rect(s1, x - 0.18, 4.98, 0.012, 1.50, RGBColor(0x3F, 0x3F, 0x46))
        add_text(s1, x, 4.94, 2.75, 0.70, num, font_size=38, color=col, font_name=FONT_NUM)
        add_text(s1, x, 5.70, 2.75, 0.28, lbl, font_size=9.5, color=C_WHITE, font_name=FONT_HEAD)
        add_text(s1, x, 5.98, 2.75, 0.45, sub, font_size=10.5, color=C_LIGHT_GRAY, font_name=FONT_BODY)

    add_swiss_footer(s1, 1, total, on_dark=True)
    set_notes(
        s1,
        "[TIME: 0:45]\n"
        "• Think about walking into a grocery store on Sunday afternoon and finding the milk shelf empty—or passing bins of discounted produce about to expire on Monday.\n"
        "• StockWise AI tackles that exact daily retail problem across 53 stores and 14 core grocery aisles: forecasting 16 days ahead with 87.8% accuracy and 94.8% direct fill rate, translating forecasts into store-ready orders, and explaining every prediction in plain English.\n"
        "• Let's walk through the problem, why it matters, our results in plain-English metrics, how the AI assistant works, and future implications.",
    )

    # ==================================================================
    # SLIDE 2 — 50/50 SPLIT CANVAS: THE PROBLEM (~1:30)
    # ==================================================================
    s2 = prs.slides.add_slide(blank)
    set_bg(s2, C_WHITE)
    # Right half Platinum gray split!
    add_rect(s2, 6.666, 0, 6.667, 7.5, C_PLATINUM)
    # Top Swiss rule
    add_rect(s2, 0.70, 0.34, 11.93, 0.022, C_BLACK)
    add_rect(s2, 0.70, 0.34, 1.35, 0.055, C_VERMILION)
    add_text(s2, 0.70, 0.45, 7.0, 0.25, "01  /  THE PROBLEM", font_size=9.5, color=C_VERMILION, font_name=FONT_HEAD)
    add_text(s2, 0.70, 0.70, 11.93, 0.50, "Grocery ordering fails in both directions.", font_size=26, color=C_BLACK, font_name=FONT_HEAD)
    add_rect(s2, 0.70, 1.34, 11.93, 0.012, C_RULE)

    # Left half: Stockouts
    add_text(s2, 0.70, 1.68, 5.4, 0.30, "SIDE A  ·  UNDER-ORDERING", font_size=10, color=C_VERMILION, font_name=FONT_HEAD)
    add_text(s2, 0.70, 2.00, 5.4, 0.58, "Empty Shelves", font_size=30, color=C_BLACK, font_name=FONT_HEAVY)
    add_swiss_list(
        s2,
        0.70,
        2.78,
        5.35,
        2.55,
        [
            ("Lost basket revenue:", "When everyday staples like milk, bread, or beverages run out, shoppers walk away empty-handed."),
            ("Permanent customer churn:", "Repeated stockouts push loyal families to switch supermarkets."),
            ("Emergency scrambling:", "Managers burn hours chasing rush deliveries instead of running the store."),
        ],
        marker_color=C_VERMILION,
    )

    # Right half: Overstocking
    add_text(s2, 7.22, 1.68, 5.4, 0.30, "SIDE B  ·  OVER-ORDERING", font_size=10, color=C_BLACK, font_name=FONT_HEAD)
    add_text(s2, 7.22, 2.00, 5.4, 0.58, "Spoiled Food", font_size=30, color=C_BLACK, font_name=FONT_HEAVY)
    add_swiss_list(
        s2,
        7.22,
        2.78,
        5.35,
        2.55,
        [
            ("Days-short shelf life:", "Produce, dairy, bakery, and meats expire fast—turning surplus directly into landfill."),
            ("Margin erosion:", "Last-minute clearance markdowns wipe out thin supermarket profits."),
            ("Frozen cash & space:", "Crowded backrooms slow receiving and tie up working capital."),
        ],
        marker_color=C_BLACK,
    )

    # Bottom obsidian thesis band
    add_rect(s2, 0.70, 5.64, 11.93, 1.12, C_BLACK)
    add_text(s2, 0.98, 5.78, 2.4, 0.84, "WHY RULES FAIL", font_size=11.5, color=C_VERMILION, font_name=FONT_HEAD, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s2, 3.32, 5.86, 0.015, 0.68, RGBColor(0x52, 0x52, 0x52))
    add_text(
        s2,
        3.58,
        5.78,
        8.75,
        0.84,
        "Most stores still order using rules of thumb like \"the average of the last three Fridays\"—rules that break the instant a holiday, payday, weekend surge, or promotion hits.",
        font_size=13.2,
        color=C_WHITE,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_swiss_footer(s2, 2, total)
    set_notes(
        s2,
        "[TIME: 1:30]\n"
        "• Grocery managers face a daily tightrope: under-order and lose customers to empty shelves; over-order and throw spoiled fresh food in the dumpster.\n"
        "• Simple backward-looking rules like averaging the last three Fridays fail whenever holidays, paydays, or promotions shift demand.\n"
        "TRANSITION: Why is solving this problem so urgent in grocery retail?",
    )

    # ==================================================================
    # SLIDE 3 — OPEN SWISS TYPOGRAPHIC COLUMNS: WHY IT MATTERS (~1:15)
    # ==================================================================
    s3 = prs.slides.add_slide(blank)
    add_swiss_header(
        s3,
        "02  /  Why It Matters",
        "In 1–3% margin retail, accuracy protects profit and planet.",
        "Better daily forecasts compound across customer loyalty, food sustainability, and store-team confidence.",
    )

    pillars = [
        ("01", "Shoppers", "Keep everyday staples on the shelf", "Anticipates weekend rushes and payday spikes so families finish their full shopping list in one trip.", C_COBALT),
        ("02", "Margins & Waste", "Stop spoilage before trucks roll", "Directly targets short-shelf-life aisles—Produce, Dairy, Bakery, Meats, Poultry, Deli—cutting markdowns and landfill waste.", C_VERMILION),
        ("03", "Store Teams", "Replace guesswork with clarity", "Turns hours of spreadsheet ordering into clear, reviewable quantities—with plain-English explanations managers actually trust.", C_BLACK),
    ]
    for idx, (num, tag, head, body, col) in enumerate(pillars):
        x = 0.70 + idx * 4.10
        if idx > 0:
            add_rect(s3, x - 0.22, 1.98, 0.012, 3.60, C_RULE)
        add_text(s3, x, 1.92, 1.5, 0.85, num, font_size=46, color=col, font_name=FONT_NUM)
        add_text(s3, x, 2.84, 3.65, 0.26, tag.upper(), font_size=9.5, color=col, font_name=FONT_HEAD)
        add_text(s3, x, 3.12, 3.65, 0.62, head, font_size=18, color=C_BLACK, font_name=FONT_HEAD)
        add_text(s3, x, 3.84, 3.65, 1.75, body, font_size=13.2, color=C_GRAY)

    # Stark minimal Cobalt accent rule + bottom statement
    add_rect(s3, 0.70, 5.90, 11.93, 0.88, C_PLATINUM)
    add_rect(s3, 0.70, 5.90, 0.10, 0.88, C_COBALT)
    add_text(
        s3,
        1.02,
        6.00,
        11.35,
        0.68,
        "Bottom line: Improving forecast accuracy by just 5.5 percentage points across 53 stores prevented 680,000+ mis-ordered units in a single 16-day window.",
        font_size=13.8,
        color=C_BLACK,
        font_name=FONT_HEAD,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_swiss_footer(s3, 3, total)
    set_notes(
        s3,
        "[TIME: 1:15]\n"
        "• Supermarkets earn roughly 1% to 3% net margin—every avoided stockout and every avoided bin of spoiled produce matters immediately.\n"
        "• Across 53 stores, just a 5.5-point accuracy gain prevented over 680,000 mis-ordered units in 16 days.\n"
        "TRANSITION: Here is how StockWise AI works from end to end.",
    )

    # ==================================================================
    # SLIDE 4 — HORIZONTAL SWISS PROCESS LINE: OUR SOLUTION (~1:15)
    # ==================================================================
    s4 = prs.slides.add_slide(blank)
    add_swiss_header(
        s4,
        "03  /  The Solution",
        "Four steps from raw store history to confident daily orders.",
        "One cohesive workflow combining machine learning accuracy, practical order math, and plain-English AI.",
    )

    # Horizontal connector line across the 4 steps
    add_rect(s4, 1.05, 2.38, 10.6, 0.03, C_BLACK)
    steps = [
        ("01", "Learn Rhythms", "Studies 2+ years of history across 53 stores & 14 daily grocery aisles—learning weekend, holiday, payday, and promo effects.", C_BLACK),
        ("02", "Forecast 16 Days", "Predicts daily unit demand 16 days ahead using only information genuinely known on order day (zero data leakage).", C_COBALT),
        ("03", "Size Orders", "Adds a risk-based safety cushion (80%–99% target in-stock rate) and subtracts current stock on hand.", C_COBALT),
        ("04", "Explain & Test", "An interactive AI assistant explains 'Why?' in plain English and runs live 'What-If' promotion scenarios.", C_VERMILION),
    ]
    for idx, (num, head, desc, col) in enumerate(steps):
        x = 0.70 + idx * 3.06
        # Square Swiss step node sitting on the horizontal line
        node = add_rect(s4, x, 2.08, 0.64, 0.64, col)
        tf = node.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = num
        r.font.name = FONT_NUM
        r.font.size = Pt(16)
        r.font.color.rgb = C_WHITE

        add_text(s4, x, 2.94, 2.75, 0.42, head, font_size=17, color=C_BLACK, font_name=FONT_HEAD)
        add_text(s4, x, 3.42, 2.75, 1.85, desc, font_size=12.8, color=C_GRAY)

    # Minimal scope footer strip (pure typographic rules)
    add_rect(s4, 0.70, 5.54, 11.93, 0.02, C_BLACK)
    scope = [
        ("589,596", "Cleaned daily sales records"),
        ("53 Stores", "5 store formats (A–E)"),
        ("14 Aisles", "Core daily grocery categories"),
        ("11,872", "Unseen forecasts tested"),
    ]
    for idx, (big, sub) in enumerate(scope):
        x = 0.70 + idx * 3.06
        add_text(s4, x, 5.72, 2.75, 0.50, big, font_size=26, color=C_COBALT if idx == 3 else C_BLACK, font_name=FONT_NUM)
        add_text(s4, x, 6.24, 2.75, 0.36, sub, font_size=11, color=C_GRAY)

    add_swiss_footer(s4, 4, total)
    set_notes(
        s4,
        "[TIME: 1:15]\n"
        "• StockWise AI turns raw sales logs into store-ready decisions in four steps: Learn real store rhythms, Forecast 16 days ahead without leakage, Size practical orders with safety cushions, and Explain every answer in plain English.\n"
        "TRANSITION: First, let's look at the shopper rhythms we uncovered in two years of store data.",
    )

    # ==================================================================
    # SLIDE 5 — FULL-BLEED DATA CANVAS: SHOPPER INSIGHTS (~1:15)
    # ==================================================================
    s5 = prs.slides.add_slide(blank)
    add_swiss_header(
        s5,
        "04  /  Shopper Insights",
        "Grocery demand follows sharp, repeatable rhythms.",
        "Two years of historical store sales (Jun 2015 – Jul 2017) show why flat averages always miss.",
    )

    s5.shapes.add_picture(str(charts["eda_drivers"]), Inches(0.70), Inches(1.74), width=Inches(11.93))

    add_rect(s5, 0.70, 5.84, 11.93, 0.015, C_BLACK)
    callouts5 = [
        ("+30% Weekend Surge", "Saturday & Sunday volume climbs 30% over weekdays; Thursday dips 16% below average.", C_COBALT),
        ("+9–11% Holidays & Promos", "Holiday and heavy promo days shift demand sharply—and differently by neighborhood.", C_VERMILION),
        ("+34% December Peak", "Year-end grocery shopping rises a full third above a typical month.", C_BLACK),
    ]
    for idx, (h, b, col) in enumerate(callouts5):
        x = 0.70 + idx * 4.10
        add_text(s5, x, 5.96, 3.75, 0.28, h, font_size=12, color=col, font_name=FONT_HEAD)
        add_text(s5, x, 6.26, 3.75, 0.56, b, font_size=10.8, color=C_GRAY)

    add_swiss_footer(s5, 5, total)
    set_notes(
        s5,
        "[TIME: 1:15]\n"
        "• Shopper traffic is never flat: weekends surge 30%, December climbs 34%, and promotions and holidays drive major swings.\n"
        "TRANSITION: Let's see how accurately StockWise AI captures those swings—in plain-English business metrics.",
    )

    # ==================================================================
    # SLIDE 6 — ECONOMIST LEFT-RAIL KPIs + RIGHT DATA STACK (~1:30)
    # ==================================================================
    s6 = prs.slides.add_slide(blank)
    add_swiss_header(
        s6,
        "05  /  Proven Results",
        "87.8% accuracy, 94.8% direct fill rate, 31% smaller misses.",
        "Tested across 11,872 unseen store-aisle-days—measured in metrics store leaders actually understand.",
    )

    # Left vertical KPI rail (pure typographic stack, zero cards)
    rail = [
        (f"{kpis['forecast_accuracy_pct']:.1f}%", "Forecast Accuracy", f"vs. {kpis['baseline_accuracy_pct']:.1f}% simple 3-week rule", C_COBALT),
        (f"{kpis['fill_rate_pct']:.1f}%", "Direct Fill Rate", f"Demand met before safety stock (+{kpis['fill_rate_gain_pp']:.1f} pp)", C_BLACK),
        (f"{kpis['mae_units']:,.0f} u", "Avg Daily Miss (MAE)", f"Down 31% from {kpis['baseline_mae_units']:,.0f} u simple rule", C_VERMILION),
        (f"{kpis['within_15_pct_rate']:.1f}%", "Within ±15% Hit Rate", f"vs. {kpis['baseline_within_15_pct_rate']:.1f}% rule · R² = {kpis['r2']:.3f}", C_BLACK),
    ]
    for idx, (val, head, sub, col) in enumerate(rail):
        y = 1.78 + idx * 1.28
        if idx > 0:
            add_rect(s6, 0.70, y - 0.10, 3.45, 0.012, C_RULE)
        add_text(s6, 0.70, y, 3.45, 0.56, val, font_size=34, color=col, font_name=FONT_NUM)
        add_text(s6, 0.70, y + 0.56, 3.45, 0.25, head.upper(), font_size=9.5, color=C_BLACK, font_name=FONT_HEAD)
        add_text(s6, 0.70, y + 0.80, 3.45, 0.30, sub, font_size=10.5, color=C_GRAY)

    # Vertical hairline separating rail from right charts
    add_rect(s6, 4.35, 1.78, 0.012, 5.05, C_RULE)
    s6.shapes.add_picture(str(charts["benchmark_metrics"]), Inches(4.55), Inches(1.74), width=Inches(8.08))

    add_swiss_footer(s6, 6, total)
    set_notes(
        s6,
        "[TIME: 1:30]\n"
        "• Instead of opaque log-error metrics, here is the story in plain retail terms:\n"
        "  - Forecast Accuracy reaches 87.8% (vs. 82.3% with the simple 3-week rule).\n"
        "  - Direct Fill Rate—customer demand covered before adding any safety stock—jumps to 94.8%.\n"
        "  - Average daily miss drops 31%, from 185 units down to 128 units per aisle.\n"
        "  - Over 60% of all aisle-days land within ±15% of actual sales, and the model explains 96.7% of daily variation (R² = 0.967).\n"
        "TRANSITION: What do those gains translate to in real shortage and surplus units?",
    )

    # ==================================================================
    # SLIDE 7 — MID-DECK DARK CONTRAST SPLIT: INVENTORY IMPACT (~1:30)
    # ==================================================================
    s7 = prs.slides.add_slide(blank)
    set_bg(s7, C_WHITE)
    # Left obsidian thesis column (visual reset halfway through deck!)
    add_rect(s7, 0, 0, 4.55, 7.5, C_BLACK)
    add_rect(s7, 4.55, 0, 0.08, 7.5, C_COBALT)

    add_text(s7, 0.58, 0.55, 3.55, 0.28, "06  /  OPERATIONAL IMPACT", font_size=9.5, color=C_VERMILION, font_name=FONT_HEAD)
    add_text(s7, 0.58, 0.95, 3.55, 1.35, "Cutting stockouts AND waste at the same time.", font_size=24, color=C_WHITE, font_name=FONT_HEAD)

    add_rect(s7, 0.58, 2.55, 3.45, 0.015, RGBColor(0x3F, 0x3F, 0x46))
    dark_stats = [
        (f"−{kpis['unmet_demand_saved_units']/1e3:,.0f}k", "SHORTAGE UNITS PREVENTED", f"Down {kpis['unmet_demand_reduction_pct']:.0f}% vs. simple 3-week rule", C_VERMILION),
        (f"−{kpis['excess_units_saved']/1e3:,.0f}k", "SURPLUS UNITS PREVENTED", f"Down {kpis['excess_units_reduction_pct']:.0f}% — less perishable waste", C_COBALT_SOFT),
        (f"{kpis['win_rate_vs_baseline_pct']:.1f}%", "HEAD-TO-HEAD WIN RATE", "Beats simple rule across normal days, weekends & holidays", C_WHITE),
    ]
    for idx, (num, head, sub, col) in enumerate(dark_stats):
        y = 2.82 + idx * 1.32
        add_text(s7, 0.58, y, 3.55, 0.56, num, font_size=34, color=col, font_name=FONT_NUM)
        add_text(s7, 0.58, y + 0.58, 3.55, 0.26, head, font_size=9.5, color=C_WHITE, font_name=FONT_HEAD)
        add_text(s7, 0.58, y + 0.84, 3.55, 0.40, sub, font_size=10.5, color=C_LIGHT_GRAY)

    # Right white chart area
    s7.shapes.add_picture(str(charts["inventory_impact"]), Inches(4.85), Inches(0.55), width=Inches(8.08))
    add_text(s7, 4.95, 6.42, 7.9, 0.45, "Measured over 16 unseen validation days across all 53 stores and 14 core grocery families (12.4M total units sold).", font_size=10.5, color=C_GRAY)

    add_text(s7, 11.3, 7.04, 1.33, 0.26, f"07 — {total:02d}", font_size=9, color=C_LIGHT_GRAY, font_name=FONT_NUM, align=PP_ALIGN.RIGHT)
    set_notes(
        s7,
        "[TIME: 1:30]\n"
        "• Often reducing stockouts forces you to overstock—or cutting waste causes stockouts. StockWise AI improves BOTH.\n"
        "• Over just 16 days across 53 stores, it prevented 365,000 shortage units (−36%) and 315,000 surplus units (−26%).\n"
        "• Notice the bottom-right chart: the biggest gains come on weekends (86% vs. 79%) and holidays (86% vs. 80%)—exactly where simple rules break down.\n"
        "TRANSITION: Let's zoom in on one exact holiday aisle to see why.",
    )

    # ==================================================================
    # SLIDE 8 — HERO STAT STORYTELLING: HOLIDAY CASE STUDY (~1:15)
    # ==================================================================
    s8 = prs.slides.add_slide(blank)
    add_swiss_header(
        s8,
        "07  /  Case Study",
        "One holiday, one aisle: 1,408 fewer surplus units ordered.",
        "Store 1 (downtown Quito) · Beverages aisle · Friday, August 11 (Ecuador Independence Day).",
    )

    # Left: Giant oversized Swiss hero numeral + crisp 3-beat narrative
    add_text(s8, 0.70, 1.85, 5.1, 0.95, f"−{exp_aug11['error_saved_vs_baseline_units']:,.0f}", font_size=64, color=C_COBALT, font_name=FONT_NUM)
    add_text(s8, 0.70, 2.86, 5.1, 0.35, "FEWER MIS-ORDERED UNITS IN ONE AISLE", font_size=10.5, color=C_BLACK, font_name=FONT_HEAD)
    add_rect(s8, 0.70, 3.30, 5.0, 0.02, C_BLACK)

    beats = [
        ("Simple 3-Week Rule:", f"Blindly averaged the past 3 Fridays and predicted {exp_aug11['simple_baseline']:,.0f} units—unaware offices closed for Independence Day."),
        ("StockWise AI:", f"Combined the national holiday with Store 1's downtown commuter pattern and dropped its forecast to {exp_aug11['model_forecast']:,.0f} units (actual: {exp_aug11['actual_sales']:,.0f})."),
        ("At Chain Scale:", "Multiply that holiday awareness across 53 stores and short-shelf-life aisles like Produce, Dairy, and Bakery."),
    ]
    add_swiss_list(s8, 0.70, 3.55, 5.05, 3.15, beats, font_size=12.8, marker_color=C_VERMILION, space_after=12)

    # Right: Crisp unboxed chart
    s8.shapes.add_picture(str(charts["holiday_case"]), Inches(6.05), Inches(1.88), width=Inches(6.58))

    add_swiss_footer(s8, 8, total)
    set_notes(
        s8,
        "[TIME: 1:15]\n"
        "• On Friday, August 11—Ecuador's Independence Day—Store 1 sits in downtown Quito where commuters stayed home.\n"
        "• The simple rule blindly ordered 2,654 beverages; actual demand was 1,006. StockWise AI forecast 1,246—preventing 1,408 surplus units in a single aisle on a single day.\n"
        "TRANSITION: How does a store manager actually interact with these forecasts every morning?",
    )

    # ==================================================================
    # SLIDE 9 — BOOKTABS FINANCIAL TABLE: MANAGER DASHBOARD (~1:15)
    # ==================================================================
    s9 = prs.slides.add_slide(blank)
    add_swiss_header(
        s9,
        "08  /  Manager Experience",
        "An interactive dashboard built for human decisions.",
        "Managers adjust four everyday business levers in Streamlit and export a reviewable order plan in seconds.",
    )

    # Left: Numbered Swiss lever list (unboxed)
    levers = [
        ("1. Store & Aisle", "View chain-wide rollups or drill into any of 53 stores and 14 grocery aisles."),
        ("2. Days to Cover", "Slide from 1 to 16 days to match each store's delivery truck cadence."),
        ("3. Target In-Stock Rate", "Choose 80%, 90%, 95%, or 99% to trade off shelf availability vs. waste."),
        ("4. Stock on Hand", "Deducts current inventory automatically and highlights 'Low stock' aisles."),
    ]
    for idx, (head, body) in enumerate(levers):
        y = 1.88 + idx * 1.05
        add_text(s9, 0.70, y, 4.1, 0.30, head, font_size=13.5, color=C_COBALT if idx == 2 else C_BLACK, font_name=FONT_HEAD)
        add_text(s9, 0.70, y + 0.30, 4.1, 0.62, body, font_size=11.8, color=C_GRAY)

    add_rect(s9, 0.70, 6.08, 4.05, 0.02, C_BLACK)
    add_text(s9, 0.70, 6.18, 4.05, 0.56, "Decision support—not blind autopilot. Managers review and approve every order.", font_size=11.5, color=C_BLACK, font_name=FONT_HEAD)

    # Vertical divider
    add_rect(s9, 4.98, 1.85, 0.012, 4.90, C_RULE)

    # Right: Clean Booktabs-style Financial Report Table
    add_text(s9, 5.28, 1.84, 7.35, 0.32, "LIVE OUTPUT — STORE 1 RECOMMENDED ORDERS (7 DAYS · 90% TARGET)", font_size=10.5, color=C_BLACK, font_name=FONT_HEAD)
    top_rows = restock_s1.head(7)
    tbl_shape = s9.shapes.add_table(len(top_rows) + 1, 5, Inches(5.28), Inches(2.26), Inches(7.35), Inches(3.65))
    tbl = tbl_shape.table
    for i, w in enumerate([2.25, 1.25, 1.25, 1.35, 1.25]):
        tbl.columns[i].width = Inches(w)

    headers = ["PRODUCT AISLE", "7-DAY DEMAND", "SAFETY STOCK", "ORDER QTY", "STATUS"]
    for ci, h in enumerate(headers):
        cell = tbl.cell(0, ci)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_BLACK
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT if ci < 4 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT_HEAD
        r.font.size = Pt(9.5)
        r.font.color.rgb = C_WHITE

    for ri, (_, row) in enumerate(top_rows.iterrows(), start=1):
        vals = [str(row["family"]), f"{int(row['forecast_demand']):,}", f"{int(row['safety_stock']):,}", f"{int(row['order_quantity']):,}", str(row["status"])]
        bg_r = C_WHITE if ri % 2 == 1 else C_PLATINUM
        for ci, v in enumerate(vals):
            cell = tbl.cell(ri, ci)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_VERMILION_SOFT if (ci == 4 and v == "Low stock") else bg_r
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.RIGHT if ci < 4 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = v
            r.font.name = FONT_NUM if ci in (1, 2, 3) else FONT_HEAD if ci in (0, 4) else FONT_BODY
            r.font.size = Pt(10.5)
            r.font.color.rgb = C_VERMILION if (ci == 4 and v == "Low stock") else C_COBALT if ci == 3 else C_BLACK

    add_text(s9, 5.28, 6.12, 7.35, 0.50, "Formula:  Forecast Demand  +  Safety Stock  −  Stock on Hand  =  Recommended Order   ·   1-click CSV export", font_size=10.5, color=C_GRAY, font_name=FONT_HEAD)
    add_swiss_footer(s9, 9, total)
    set_notes(
        s9,
        "[TIME: 1:15]\n"
        "• Our Streamlit dashboard turns forecasts into practical order plans using four simple levers.\n"
        "• Every order stays human-approved—with 1-click CSV export for existing store ordering workflows.\n"
        "TRANSITION: And when a manager asks 'Why is the order so low or so high?', they ask our AI Agent.",
    )

    # ==================================================================
    # SLIDE 10 — EDITORIAL Q&A INTERVIEW: EXPLAINABLE AI AGENT (~1:30)
    # ==================================================================
    s10 = prs.slides.add_slide(blank)
    add_swiss_header(
        s10,
        "09  /  Explainable AI Agent",
        "Ask \"Why?\" in plain English—and simulate \"What If?\" live.",
        "Every answer is computed by 9 audited Python tools (the LLM never guesses math) with a full audit trail.",
    )

    # Left: Crisp editorial Q&A interview layout (sharp left border lines, NO chat bubbles!)
    add_rect(s10, 0.70, 1.88, 0.06, 1.90, C_COBALT)
    add_text(s10, 0.92, 1.86, 5.35, 0.45, "Q:  \"Why did Store 1 Beverages drop on Aug 11?\"", font_size=13, color=C_BLACK, font_name=FONT_HEAD)
    add_text(
        s10,
        0.92,
        2.34,
        5.35,
        1.42,
        f"A:  Aug 11 was Ecuador's Independence Day holiday. Store 1 is in downtown Quito where holiday foot traffic drops sharply—lowering the forecast to {exp_aug11['model_forecast']:,.0f} units (vs. {exp_aug11['simple_baseline']:,.0f} from a simple weekly rule).",
        font_size=12,
        color=C_GRAY,
    )

    add_rect(s10, 0.70, 4.02, 0.06, 1.65, C_VERMILION)
    add_text(s10, 0.92, 4.00, 5.35, 0.45, "Q:  \"What if we promote 20 items that Friday?\"", font_size=13, color=C_BLACK, font_name=FONT_HEAD)
    add_text(
        s10,
        0.92,
        4.48,
        5.35,
        1.15,
        "A:  Runs the live trained forecasting model with 20 promo items and reports the exact unit lift—plus an expandable JSON audit trail showing every tool call.",
        font_size=12,
        color=C_GRAY,
    )

    add_rect(s10, 0.70, 5.96, 5.55, 0.78, C_PLATINUM)
    add_text(
        s10,
        0.90,
        6.06,
        5.15,
        0.58,
        "3 Switchable Engines: Built-in Deterministic Analyst (zero API key / free)  ·  Google Gemini  ·  OpenAI.",
        font_size=11,
        color=C_BLACK,
        font_name=FONT_HEAD,
        valign=MSO_ANCHOR.MIDDLE,
    )

    # Right: Plain-English Driver Chart
    s10.shapes.add_picture(str(charts["explain_drivers"]), Inches(6.55), Inches(1.86), width=Inches(6.08))
    add_rect(s10, 6.62, 5.58, 5.95, 0.015, C_BLACK)
    add_text(
        s10,
        6.62,
        5.72,
        5.95,
        0.95,
        "Exact TreeSHAP attributions break every forecast into business drivers managers recognize—turning a 'black box' into an auditable decision partner.",
        font_size=11.5,
        color=C_GRAY,
    )

    add_swiss_footer(s10, 10, total)
    set_notes(
        s10,
        "[TIME: 1:30]\n"
        "• Trust is what turns a good model into real adoption.\n"
        "• Our AI Agent follows one strict rule: the LLM never does math. It calls 9 deterministic Python tools, prints an expandable audit trail, and plots the exact business drivers behind any prediction.\n"
        "• It even works out of the box with zero API key, or connects to Gemini or OpenAI.\n"
        "TRANSITION: Let's close with our honest current boundaries and the future roadmap.",
    )

    # ==================================================================
    # SLIDE 11 — ARCHITECTURAL TIMELINE: GUARDRAILS & FUTURE (~1:15)
    # ==================================================================
    s11 = prs.slides.add_slide(blank)
    add_swiss_header(
        s11,
        "10  /  Future Implications",
        "Honest scope today. Connected retail supply chains tomorrow.",
        "Clear current guardrails keep pilot deployment safe while charting a high-impact path forward.",
    )

    # 3-Column Swiss Roadmap with bold horizon bars
    horizons = [
        ("PHASE 01", "0–6 Months · Live Pilot", C_COBALT, [
            ("Live POS & inventory feeds:", "Replace manual stock sliders with nightly shelf & warehouse counts."),
            ("Morning risk alerts:", "Automated daily briefings on top stockout and holiday-shift aisles."),
            ("5–10 store A/B test:", "Measure real dollar impact on out-of-stocks and perishable shrink."),
        ]),
        ("PHASE 02", "6–18 Months · Deeper Signals", C_BLACK, [
            ("SKU / barcode level:", "Expand from 14 grocery aisles down to individual high-velocity UPCs."),
            ("Weather & local events:", "Capture heatwaves, storms, and neighborhood festivals."),
            ("Shelf-life optimization:", "Weigh spoilage cost directly against stockout cost per aisle."),
        ]),
        ("PHASE 03", "18+ Months · Ecosystem Scale", C_VERMILION, [
            ("Measurable waste reduction:", "Preventing over-ordering upstream reduces community food waste."),
            ("Supplier synchronization:", "Share 16-day rolling forecasts with distributors to smooth trucking."),
            ("Cross-industry blueprint:", "Transfers directly to pharmacies, restaurants, and healthcare supply."),
        ]),
    ]
    for idx, (phase, sub, col, pts) in enumerate(horizons):
        x = 0.70 + idx * 4.10
        if idx > 0:
            add_rect(s11, x - 0.22, 1.85, 0.012, 3.65, C_RULE)
        add_rect(s11, x, 1.85, 3.68, 0.08, col)
        add_text(s11, x, 2.02, 3.68, 0.30, phase, font_size=10, color=col, font_name=FONT_HEAD)
        add_text(s11, x, 2.30, 3.68, 0.42, sub, font_size=16, color=C_BLACK, font_name=FONT_HEAD)
        add_swiss_list(s11, x, 2.86, 3.68, 2.65, pts, font_size=11.8, marker_color=col, space_after=8)

    # Bottom honest guardrails strip
    add_rect(s11, 0.70, 5.74, 11.93, 1.02, C_PLATINUM)
    add_text(s11, 0.94, 5.84, 2.6, 0.82, "CURRENT\nGUARDRAILS", font_size=10.5, color=C_VERMILION, font_name=FONT_HEAD, valign=MSO_ANCHOR.MIDDLE)
    add_rect(s11, 2.75, 5.92, 0.012, 0.66, C_RULE)
    add_text(
        s11,
        3.00,
        5.84,
        9.40,
        0.82,
        "Category-level forecasts (14 aisles, not barcodes yet)   ·   Simulated stock-on-hand assumptions until linked to ERP   ·   Human-in-the-loop approvals only   ·   Zero unverified LLM math",
        font_size=11.8,
        color=C_CHARCOAL,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_swiss_footer(s11, 11, total)
    set_notes(
        s11,
        "[TIME: 1:15]\n"
        "• Today's guardrails are deliberate and transparent: category-level forecasts, simulated stock sliders, human approvals, and deterministic math.\n"
        "• Tomorrow's roadmap scales from live POS pilots to SKU-level weather and shelf-life optimization—and ultimately to cleaner, greener supply chains across grocery, pharmacy, restaurant, and healthcare operations.\n"
        "TRANSITION: Let's wrap up with three clear takeaways before Q&A and our live dashboard walkthrough.",
    )

    # ==================================================================
    # SLIDE 12 — FULL-COBALT STATEMENT CLOSER (~0:45)
    # ==================================================================
    s12 = prs.slides.add_slide(blank)
    set_bg(s12, C_COBALT)

    add_text(s12, 0.75, 0.68, 8.0, 0.30, "KEY TAKEAWAYS", font_size=10.5, color=C_COBALT_SOFT, font_name=FONT_HEAD)
    add_text(
        s12,
        0.75,
        1.06,
        11.8,
        0.90,
        "Better forecasts. Clearer explanations.\nSmarter grocery operations.",
        font_size=34,
        color=C_WHITE,
        font_name=FONT_HEAVY,
    )

    add_rect(s12, 0.75, 2.38, 11.83, 0.02, RGBColor(0x5C, 0x8A, 0xD6))
    closers = [
        ("01  /  PROBLEM SOLVED", "Replaces blind weekly rules that cause empty shelves on busy weekends and spoiled perishables on holidays."),
        ("02  /  PROVEN NUMBERS", f"{kpis['forecast_accuracy_pct']:.1f}% accuracy, {kpis['fill_rate_pct']:.1f}% direct fill rate, and {(kpis['unmet_demand_saved_units']+kpis['excess_units_saved'])/1e3:,.0f}k fewer mis-ordered units in 16 days."),
        ("03  /  HUMAN TRUST", "Combines an interactive Streamlit dashboard with an audited, plain-English AI Agent that never guesses math."),
    ]
    for idx, (tag, body) in enumerate(closers):
        x = 0.75 + idx * 4.05
        add_text(s12, x, 2.66, 3.75, 0.30, tag, font_size=10.5, color=C_COBALT_SOFT, font_name=FONT_HEAD)
        add_text(s12, x, 3.04, 3.75, 1.75, body, font_size=14, color=C_WHITE, font_name=FONT_BODY)

    # Stark Obsidian bottom bar for Live Demo & GitHub
    add_rect(s12, 0.75, 5.26, 11.83, 1.38, C_BLACK)
    add_rect(s12, 0.75, 5.26, 0.14, 1.38, C_VERMILION)
    add_text(s12, 1.18, 5.44, 11.0, 0.46, "Questions & Live Dashboard Demo", font_size=22, color=C_WHITE, font_name=FONT_HEAD)
    add_text(
        s12,
        1.18,
        5.96,
        11.0,
        0.44,
        "github.com/TajwarFahmid/StockWise-AI   ·   Ask us to inspect any store, holiday, or live 'What-If' promotion now!",
        font_size=12.5,
        color=C_LIGHT_GRAY,
        font_name=FONT_BODY,
    )

    add_swiss_footer(s12, 12, total, on_dark=True)
    set_notes(
        s12,
        "[TIME: 0:45 + Q&A / Live Demo]\n"
        "• Three things to take away: the daily tightrope between stockouts and waste, proven gains in plain retail metrics (87.8% accuracy, 94.8% direct fill rate, 680,000+ fewer mis-ordered units), and an explainable AI assistant managers can question and verify.\n"
        "• Thank you! Happy to take your questions or jump straight into our live Streamlit dashboard.",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_PATH))
    print(f"Saved Swiss Modernist presentation: {PPTX_PATH} ({len(prs.slides)} slides, {PPTX_PATH.stat().st_size:,} bytes)")
    return PPTX_PATH


if __name__ == "__main__":
    build_presentation()

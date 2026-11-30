"""Build a non-technical 12-slide executive PowerPoint deck (15-minute presentation) for StockWise AI.

Generates high-DPI charts directly from the verified project datastore and assembles
presentation/StockWise_AI_Executive_Presentation.pptx with full speaker notes and timing cues.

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

# Design Palette (matches Grocery Demand Dashboard)
C_NAVY = RGBColor(0x16, 0x20, 0x2C)
C_SLATE = RGBColor(0x25, 0x40, 0x5F)
C_TEAL = RGBColor(0x0B, 0x7A, 0x75)
C_TEAL_LIGHT = RGBColor(0xE6, 0xF4, 0xF3)
C_AMBER = RGBColor(0xC5, 0x8B, 0x1B)
C_AMBER_LIGHT = RGBColor(0xFE, 0xF3, 0xC7)
C_RED = RGBColor(0xB9, 0x1C, 0x1C)
C_RED_LIGHT = RGBColor(0xFE, 0xE2, 0xE2)
C_GREEN = RGBColor(0x15, 0x80, 0x3D)
C_GREEN_LIGHT = RGBColor(0xDC, 0xFC, 0xE7)
C_BG = RGBColor(0xF4, 0xF7, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BORDER = RGBColor(0xDC, 0xE4, 0xEE)
C_MUTED = RGBColor(0x5A, 0x6B, 0x7D)
C_INK = RGBColor(0x1E, 0x29, 0x3B)

HEX_NAVY = "#16202C"
HEX_SLATE = "#25405F"
HEX_TEAL = "#0B7A75"
HEX_AMBER = "#C58B1B"
HEX_RED = "#B91C1C"
HEX_MUTED = "#5A6B7D"
HEX_GRID = "#E2E8F0"

FONT_MAIN = "Segoe UI"


# ------------------------------------------------------------------
# 1. Generate high-DPI executive charts from real project data
# ------------------------------------------------------------------
def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=HEX_MUTED, labelsize=10)
    ax.set_facecolor("white")


def generate_charts(store: StockwiseDataStore) -> dict[str, Path]:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial"]

    # Chart 1 (Slide 5): Weekday shopping rhythm + Special-day demand swings
    eda = store.eda
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=260, gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("white")

    wk = eda["weekday"]
    wk_pct = [(v - 1.0) * 100 for v in wk]
    colors_wk = [HEX_TEAL if v >= 0 else HEX_SLATE for v in wk_pct]
    bars1 = ax1.bar(WEEKDAY_NAMES, wk_pct, color=colors_wk, width=0.62, zorder=3)
    ax1.axhline(0, color=HEX_MUTED, linewidth=1.1, linestyle="--", zorder=2)
    ax1.grid(axis="y", color=HEX_GRID, linestyle="-", linewidth=0.8, zorder=0)
    _style_ax(ax1)
    ax1.set_title("Daily Demand vs. Typical Day (%)", fontsize=12, fontweight="bold", color=HEX_NAVY, pad=12)
    ax1.set_ylim(-24, 30)
    for bar, val in zip(bars1, wk_pct):
        y_pos = val + 1.2 if val >= 0 else val - 3.0
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:+.0f}%",
            ha="center",
            va="bottom" if val >= 0 else "top",
            fontsize=9.5,
            fontweight="bold",
            color=HEX_TEAL if val >= 0 else HEX_SLATE,
        )

    # Right panel: key non-weekday swings (Holidays, Heavy Promos, December)
    pv = eda["promo"]["values"]
    dv = eda["daytype"]["values"]
    dec_lift = (eda["month"][11] - 1.0) * 100
    wkend_lift = (((wk[5] + wk[6]) / 2.0) / (sum(wk[:5]) / 5.0) - 1.0) * 100
    promo_lift = (pv[-1] / pv[0] - 1.0) * 100
    hol_lift = (dv[1] / dv[0] - 1.0) * 100

    ev_labels = ["Holidays &\nEvents", "Heavy Promo\nDays (11+ items)", "Weekends vs.\nWeekdays", "December\nSeason Peak"]
    ev_vals = [hol_lift, promo_lift, wkend_lift, dec_lift]
    bars2 = ax2.barh(ev_labels, ev_vals, color=[HEX_AMBER, HEX_TEAL, HEX_TEAL, HEX_SLATE], height=0.55, zorder=3)
    ax2.grid(axis="x", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_ax(ax2)
    ax2.set_title("Biggest Demand Swings Learned From History", fontsize=12, fontweight="bold", color=HEX_NAVY, pad=12)
    ax2.set_xlim(0, max(ev_vals) * 1.28)
    for bar, val in zip(bars2, ev_vals):
        ax2.text(
            val + 0.9,
            bar.get_y() + bar.get_height() / 2,
            f"+{val:.0f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=HEX_NAVY,
        )

    plt.tight_layout(pad=1.8)
    p1 = ASSETS_DIR / "chart_eda_drivers.png"
    fig.savefig(p1, dpi=260, facecolor="white")
    plt.close(fig)
    paths["eda_drivers"] = p1

    # Chart 2 (Slide 6): Benchmark Error Reduction + 16-Day Actual vs. Forecast Trend
    kpis = store.compute_kpis()
    daily = store.daily_series()
    bench = {b["model"]: b["wape"] * 100 for b in store.metadata["benchmarks"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 3.8), dpi=260, gridspec_kw={"width_ratios": [1.0, 1.35]})
    fig.patch.set_facecolor("white")

    m_labels = [
        "Flat 28-Day\nAverage",
        "Simple 3-Week\nWeekday Rule",
        "Basic AI\n(No History)",
        "StockWise AI\n(Final Model)",
    ]
    m_vals = [
        bench["28-day rolling average (flat)"],
        bench["Weekday average (last 3 same weekdays)"],
        bench["LightGBM v1 (no sales history)"],
        bench["LightGBM time-series"],
    ]
    m_cols = ["#94A3B8", HEX_AMBER, HEX_SLATE, HEX_TEAL]
    bars = ax1.barh(m_labels, m_vals, color=m_cols, height=0.55, zorder=3)
    ax1.grid(axis="x", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_ax(ax1)
    ax1.set_title("Forecast Error Rate (Lower Is Better)", fontsize=11.5, fontweight="bold", color=HEX_NAVY, pad=10)
    ax1.set_xlim(0, max(m_vals) * 1.24)
    ax1.set_xlabel("Average Error (% of Total Sales)", fontsize=9.5, color=HEX_MUTED)
    for bar, val in zip(bars, m_vals):
        ax1.text(
            val + 0.4,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=10,
            fontweight="bold",
            color=HEX_TEAL if val == m_vals[-1] else HEX_NAVY,
        )

    dates_short = [d[5:] for d in daily["date"]]
    ax2.plot(dates_short, daily["sales"] / 1e3, color=HEX_SLATE, linewidth=2.6, marker="o", markersize=4.5, label="Actual Sales")
    ax2.plot(dates_short, daily["pred"] / 1e3, color=HEX_TEAL, linewidth=2.6, linestyle="--", marker="D", markersize=4.2, label="StockWise AI")
    ax2.plot(dates_short, daily["baseline"] / 1e3, color=HEX_AMBER, linewidth=1.8, linestyle=":", label="Simple 3-Week Rule")
    ax2.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_ax(ax2)
    ax2.set_title("16-Day Backtest Across All 53 Stores (Thousands of Units)", fontsize=11.5, fontweight="bold", color=HEX_NAVY, pad=10)
    ax2.set_xticks(range(0, len(dates_short), 2))
    ax2.set_xticklabels([dates_short[i] for i in range(0, len(dates_short), 2)], fontsize=9)
    ax2.set_ylabel("Daily Units (Thousands)", fontsize=9.5, color=HEX_MUTED)
    ax2.legend(frameon=False, loc="upper right", fontsize=9)

    plt.tight_layout(pad=1.6)
    p2 = ASSETS_DIR / "chart_benchmark_and_trend.png"
    fig.savefig(p2, dpi=260, facecolor="white")
    plt.close(fig)
    paths["benchmark_trend"] = p2

    # Chart 3 (Slide 7): Holiday Case Study — Store 1 Beverages on Aug 11, 2017
    exp_aug11 = store.explain_prediction(1, "BEVERAGES", "2017-08-11")
    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=260)
    fig.patch.set_facecolor("white")

    c_labels = ["Simple 3-Week\nRule", "StockWise AI\nForecast", "Actual\nSales"]
    c_vals = [exp_aug11["simple_baseline"], exp_aug11["model_forecast"], exp_aug11["actual_sales"]]
    c_cols = [HEX_AMBER, HEX_TEAL, HEX_SLATE]
    bars = ax.bar(c_labels, c_vals, color=c_cols, width=0.52, zorder=3)
    ax.grid(axis="y", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_ax(ax)
    ax.set_title("Store 1 Beverages — Independence Day (Aug 11)", fontsize=12, fontweight="bold", color=HEX_NAVY, pad=12)
    ax.set_ylabel("Units Sold / Forecasted", fontsize=10, color=HEX_MUTED)
    ax.set_ylim(0, max(c_vals) * 1.22)
    for bar, val in zip(bars, c_vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 65,
            f"{val:,.0f} units",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color=HEX_NAVY,
        )

    # Annotate overstock prevented
    saved = exp_aug11["error_saved_vs_baseline_units"]
    ax.annotate(
        f"~{saved:,.0f} fewer units\nof over-ordering error!",
        xy=(1, c_vals[1] + 220),
        xytext=(0.55, c_vals[0] * 0.88),
        fontsize=9.5,
        fontweight="bold",
        color=HEX_TEAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#E6F4F3", edgecolor=HEX_TEAL, linewidth=1.1),
        arrowprops=dict(arrowstyle="->", color=HEX_TEAL, lw=1.6),
    )

    plt.tight_layout(pad=1.2)
    p3 = ASSETS_DIR / "chart_holiday_case_study.png"
    fig.savefig(p3, dpi=260, facecolor="white")
    plt.close(fig)
    paths["holiday_case"] = p3

    # Chart 4 (Slide 9): Plain-English Explanation Drivers (Top 6 individual drivers in Units, zero overlap)
    friendly_names = {
        "any_holiday": "National Holiday (Aug 11)",
        "sales_roll_mean_28": "28-Day Store Sales Avg",
        "sales_lag_28": "Same Friday 4 Wks Ago",
        "sales_lag_35": "Same Friday 5 Wks Ago",
        "sales_lag_21": "Same Friday 3 Wks Ago",
        "sales_lag_16": "Sales 16 Days Earlier",
        "sales_lag_17": "Sales 17 Days Earlier",
        "sales_roll_mean_7": "Recent 7-Day Sales Avg",
        "sales_roll_std_7": "Recent Sales Volatility",
        "store_nbr": "Store 1 Location Pattern",
        "family": "Beverages Aisle Baseline",
        "dow": "Friday Shopping Pattern",
        "dom": "Day of Month (11th)",
        "month": "August Seasonality",
        "onpromotion": "Items on Promo Today",
        "promo_roll_7": "7-Day Promo Activity",
        "promo_lag_1": "Promos Yesterday",
        "promo_lead_1": "Promos Tomorrow",
        "is_weekend": "Weekday vs. Weekend",
        "is_payday": "Non-Payday Effect",
    }
    top_pos = [c for c in exp_aug11["all_contributions"] if c["approx_unit_impact"] > 0][:3]
    top_neg = [c for c in exp_aug11["all_contributions"] if c["approx_unit_impact"] < 0][:3]
    picked = sorted(top_pos + top_neg, key=lambda c: c["approx_unit_impact"])

    g_labels = [friendly_names.get(c["feature"], c["label"]) for c in picked]
    g_vals = [c["approx_unit_impact"] for c in picked]
    g_cols = [HEX_RED if v < 0 else HEX_TEAL for v in g_vals]

    fig, ax = plt.subplots(figsize=(5.85, 3.25), dpi=260)
    fig.patch.set_facecolor("white")
    bars = ax.barh(g_labels, g_vals, color=g_cols, height=0.56, zorder=3)
    ax.axvline(0, color=HEX_MUTED, linewidth=1.2, zorder=2)
    ax.grid(axis="x", color=HEX_GRID, linewidth=0.8, zorder=0)
    _style_ax(ax)
    ax.set_title("Top Drivers Behind Store 1's Aug 11 Forecast", fontsize=11, fontweight="bold", color=HEX_NAVY, pad=10)
    ax.set_xlabel("Approximate Impact on Forecast (Units)", fontsize=9.5, color=HEX_MUTED)
    max_abs = max(abs(v) for v in g_vals) or 100.0
    pad_l = max(abs(min(g_vals)) * 1.90, max_abs * 0.75)
    pad_r = max(abs(max(g_vals)) * 1.42, max_abs * 0.45)
    ax.set_xlim(-pad_l, pad_r)
    span = pad_l + pad_r
    for bar, val in zip(bars, g_vals):
        if val >= 0:
            ax.text(
                val + span * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+,.0f} u",
                va="center",
                ha="left",
                fontsize=9.2,
                fontweight="bold",
                color=HEX_TEAL,
            )
        else:
            ax.text(
                val - span * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{val:+,.0f} u",
                va="center",
                ha="right",
                fontsize=9.2,
                fontweight="bold",
                color=HEX_RED,
            )

    plt.tight_layout(pad=1.0)
    p4 = ASSETS_DIR / "chart_explain_drivers.png"
    fig.savefig(p4, dpi=260, facecolor="white")
    plt.close(fig)
    paths["explain_drivers"] = p4

    return paths


# ------------------------------------------------------------------
# 2. PowerPoint Layout Helpers
# ------------------------------------------------------------------
def set_slide_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color: RGBColor, border_color: RGBColor | None = None, radius: bool = True):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color is not None:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(1.0)
    else:
        shp.line.fill.background()
    if radius:
        try:
            shp.adjustments[0] = 0.06
        except Exception:
            pass
    return shp


def add_textbox(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    font_size: float = 14,
    bold: bool = False,
    color: RGBColor = C_INK,
    align=PP_ALIGN.LEFT,
    valign=MSO_ANCHOR.TOP,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.name = FONT_MAIN
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = color
    return tb


def add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: float = 13.5,
    lead_color: RGBColor = C_NAVY,
    body_color: RGBColor = C_INK,
    space_after: float = 9,
):
    """Add clean bold-lead bullet paragraphs (no cramped walls of text)."""
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2

        r_dot = p.add_run()
        r_dot.text = "•  "
        r_dot.font.name = FONT_MAIN
        r_dot.font.size = Pt(font_size)
        r_dot.font.bold = True
        r_dot.font.color.rgb = C_TEAL

        if lead:
            r_lead = p.add_run()
            r_lead.text = lead + " "
            r_lead.font.name = FONT_MAIN
            r_lead.font.size = Pt(font_size)
            r_lead.font.bold = True
            r_lead.font.color.rgb = lead_color

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = FONT_MAIN
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = body_color
    return tb


def add_header(slide, kicker: str, title: str, subtitle: str | None = None) -> None:
    set_slide_bg(slide, C_BG)
    # Top accent bar
    add_rect(slide, 0, 0, 13.333, 0.08, C_TEAL, radius=False)
    # Eyebrow badge
    badge = add_rect(slide, 0.65, 0.30, max(1.6, len(kicker) * 0.115 + 0.35), 0.30, C_TEAL_LIGHT, radius=True)
    tf = badge.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = kicker.upper()
    r.font.name = FONT_MAIN
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = C_TEAL

    add_textbox(slide, 0.65, 0.66, 12.0, 0.55, title, font_size=25, bold=True, color=C_NAVY)
    if subtitle:
        add_textbox(slide, 0.65, 1.18, 12.0, 0.35, subtitle, font_size=13, color=C_MUTED)


def add_footer(slide, slide_num: int, total_slides: int = 12, dark: bool = False) -> None:
    ink = RGBColor(0x94, 0xA3, 0xB8) if dark else C_MUTED
    add_textbox(slide, 0.65, 7.05, 8.0, 0.3, "StockWise AI  ·  Smarter Grocery Inventory Forecasting", font_size=9.5, color=ink)
    add_textbox(slide, 11.2, 7.05, 1.5, 0.3, f"{slide_num} / {total_slides}", font_size=9.5, bold=True, color=ink, align=PP_ALIGN.RIGHT)


def set_notes(slide, notes_text: str) -> None:
    notes_slide = slide.notes_slide
    tf = notes_slide.notes_text_frame
    tf.text = notes_text


# ------------------------------------------------------------------
# 3. Build All 12 Slides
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
    blank_layout = prs.slide_layouts[6]

    total = 12

    # ==================================================================
    # SLIDE 1 — HERO TITLE SLIDE (~0:45)
    # ==================================================================
    s1 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s1, C_NAVY)
    # Accent left vertical stripe & subtle right panel
    add_rect(s1, 0, 0, 0.22, 7.5, C_TEAL, radius=False)
    add_rect(s1, 9.25, 0.95, 3.45, 5.55, C_SLATE, border_color=RGBColor(0x33, 0x52, 0x75), radius=True)

    # Pill tag
    pill = add_rect(s1, 0.85, 1.15, 3.15, 0.38, RGBColor(0x11, 0x3D, 0x42), border_color=C_TEAL, radius=True)
    p = pill.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "EXECUTIVE PROJECT OVERVIEW"
    r.font.name = FONT_MAIN
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = RGBColor(0x5E, 0xEA, 0xD4)

    add_textbox(s1, 0.85, 1.80, 8.0, 1.65, "StockWise AI", font_size=48, bold=True, color=C_WHITE)
    add_textbox(
        s1,
        0.85,
        2.85,
        8.0,
        1.15,
        "Smarter Grocery Inventory Through\nExplainable AI",
        font_size=26,
        bold=False,
        color=RGBColor(0xCB, 0xD5, 0xE1),
    )
    add_textbox(
        s1,
        0.85,
        4.25,
        7.9,
        0.95,
        "Helping store managers order the right amount—every store, every aisle, every day—while clearly explaining why.",
        font_size=15,
        color=RGBColor(0x94, 0xA3, 0xB8),
    )

    # Right summary card stats
    add_textbox(s1, 9.55, 1.25, 2.9, 0.4, "AT A GLANCE", font_size=11, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    hero_stats = [
        (f"{kpis['wape_reduction_pct']:.0f}%", "Fewer forecast errors vs.\ntraditional store rules"),
        ("53 Stores", "Tested across 14 everyday\ngrocery categories"),
        ("16 Days", "Rolling look-ahead with\nmanager-ready order plans"),
        ("Plain English", "Interactive AI assistant that\nexplains every prediction"),
    ]
    for idx, (big, desc) in enumerate(hero_stats):
        y = 1.82 + idx * 1.12
        add_textbox(s1, 9.55, y, 2.9, 0.45, big, font_size=22, bold=True, color=C_WHITE)
        add_textbox(s1, 9.55, y + 0.42, 2.9, 0.52, desc, font_size=10.5, color=RGBColor(0xCB, 0xD5, 0xE1))

    add_textbox(s1, 0.85, 6.20, 7.8, 0.4, "15-Minute Non-Technical Briefing  ·  Problem · Solution · Impact · Future", font_size=11.5, color=RGBColor(0x64, 0x74, 0x8B))
    add_footer(s1, 1, total, dark=True)
    set_notes(
        s1,
        "[TIME: 0:45]\n"
        "OPENING HOOK:\n"
        "• Think about the last time you walked into a grocery store on a Sunday afternoon and found the milk shelf empty—or walked past bins of discounted produce about to expire.\n"
        "• Behind that everyday experience is one of retail's hardest daily decisions: how much of each product category should each store order?\n"
        "• Over the next 15 minutes, I'll introduce StockWise AI—what problem it solves, why it matters, how it outperforms traditional rules by over 30%, and how explainable AI puts store managers in the driver's seat.\n"
        "TRANSITION: Let's start with why grocery ordering is such a high-stakes balancing act.",
    )

    # ==================================================================
    # SLIDE 2 — THE PROBLEM (~1:30)
    # ==================================================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(
        s2,
        "The Problem",
        "The Grocery Balancing Act: Empty Shelves vs. Spoiled Food",
        "Every day, store managers have to guess demand across dozens of aisles—and being wrong in either direction is costly.",
    )

    # Left Card: Order Too Little (Stockouts)
    add_rect(s2, 0.65, 1.72, 5.85, 3.65, C_WHITE, C_BORDER)
    add_rect(s2, 0.65, 1.72, 5.85, 0.10, C_RED, radius=False)
    add_textbox(s2, 0.92, 1.98, 5.3, 0.42, "Order Too Little  →  Empty Shelves", font_size=18, bold=True, color=C_RED)
    add_bullets(
        s2,
        0.92,
        2.50,
        5.3,
        2.65,
        [
            ("Lost immediate sales:", "When staples like beverages, bread, or dairy run out, shoppers walk away empty-handed."),
            ("Eroded customer trust:", "Repeated stockouts push loyal families to switch to competing supermarkets."),
            ("Emergency scramble:", "Managers spend hours chasing rush deliveries and fielding frustrated customers."),
        ],
        font_size=13.5,
    )

    # Right Card: Order Too Much (Waste)
    add_rect(s2, 6.83, 1.72, 5.85, 3.65, C_WHITE, C_BORDER)
    add_rect(s2, 6.83, 1.72, 5.85, 0.10, C_AMBER, radius=False)
    add_textbox(s2, 7.10, 1.98, 5.3, 0.42, "Order Too Much  →  Spoiled Food & Cash Tied Up", font_size=18, bold=True, color=C_AMBER)
    add_bullets(
        s2,
        7.10,
        2.50,
        5.3,
        2.65,
        [
            ("Fresh food spoils fast:", "Produce, bakery, meats, and dairy lose value in days—turning overstock straight into landfill."),
            ("Shrinking profit margins:", "Heavy clearance markdowns eat directly into already thin grocery margins."),
            ("Crowded backrooms:", "Excess inventory clogs storage space and ties up working capital."),
        ],
        font_size=13.5,
    )

    # Bottom banner: Why rules of thumb fail
    add_rect(s2, 0.65, 5.60, 12.03, 1.22, C_SLATE, radius=True)
    add_textbox(s2, 0.95, 5.75, 11.4, 0.35, "WHY TRADITIONAL ORDERING BREAKS DOWN", font_size=10.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(
        s2,
        0.95,
        6.08,
        11.4,
        0.65,
        "Most stores rely on simple rules—like \"order the average of the last 3 Fridays.\" Those rules fail the moment a holiday, payday, weekend surge, or big store promotion hits.",
        font_size=13.5,
        color=C_WHITE,
    )
    add_footer(s2, 2, total)
    set_notes(
        s2,
        "[TIME: 1:30]\n"
        "KEY POINTS:\n"
        "• Grocery stores operate on a razor's edge between two painful failures.\n"
        "• On the left: under-ordering leads to empty shelves, immediate lost revenue, and lost customer loyalty.\n"
        "• On the right: over-ordering perishables like produce, meats, and dairy means spoiled food, markdowns, and wasted money.\n"
        "• Why does this keep happening? Because simple rules of thumb—like averaging the last three Fridays—are blind to upcoming holidays, paydays, and promotions.\n"
        "TRANSITION: So why is solving this problem so urgent right now?",
    )

    # ==================================================================
    # SLIDE 3 — WHY THIS MATTERS (~1:15)
    # ==================================================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(
        s3,
        "Why It Matters",
        "Better Demand Forecasting Pays Off Across Revenue, Waste, and People",
        "In high-volume, thin-margin grocery retail, small improvements in daily ordering accuracy compound into major business value.",
    )

    pillars = [
        (
            "01  ·  CUSTOMERS",
            "Keep Everyday Essentials In Stock",
            C_TEAL,
            [
                ("Higher shelf availability:", "Anticipates weekend rushes and payday spikes before shelves empty."),
                ("Stronger basket size:", "Shoppers buy more when their full grocery list is available in one trip."),
                ("Consistent experience:", "Works reliably across all 53 store formats—from neighborhood shops to mega-stores."),
            ],
        ),
        (
            "02  ·  MARGINS & SUSTAINABILITY",
            "Cut Preventable Food Waste",
            C_GREEN,
            [
                ("Less spoilage:", "Directly targets perishable aisles—Produce, Dairy, Bakery, Meats, Poultry, Deli."),
                ("Fewer markdowns:", "Protects gross margin by avoiding panic end-of-week discounting."),
                ("Environmental win:", "Ordering accurately reduces food waste before it ever enters the store."),
            ],
        ),
        (
            "03  ·  STORE TEAMS",
            "Turn Guesswork Into Confidence",
            C_SLATE,
            [
                ("Save manager hours:", "Replaces spreadsheet guesswork with clear, ready-to-review order quantities."),
                ("Explainable trust:", "Managers see WHY a number went up or down—no mystery \"black box.\""),
                ("Test before acting:", "Teams can preview promotion or holiday impacts before placing orders."),
            ],
        ),
    ]

    for idx, (tag, head, accent, pts) in enumerate(pillars):
        x = 0.65 + idx * 4.10
        add_rect(s3, x, 1.75, 3.83, 4.10, C_WHITE, C_BORDER)
        add_rect(s3, x, 1.75, 3.83, 0.10, accent, radius=False)
        add_textbox(s3, x + 0.24, 1.98, 3.35, 0.30, tag, font_size=10, bold=True, color=accent)
        add_textbox(s3, x + 0.24, 2.28, 3.35, 0.62, head, font_size=16.5, bold=True, color=C_NAVY)
        add_bullets(s3, x + 0.24, 3.00, 3.35, 2.70, pts, font_size=12.5, space_after=8)

    # Bottom quote/takeaway strip
    add_rect(s3, 0.65, 6.05, 12.03, 0.78, C_TEAL_LIGHT, C_TEAL)
    add_textbox(
        s3,
        0.92,
        6.20,
        11.5,
        0.48,
        "Bottom line: Grocery chains typically operate on 1–3% net margins—cutting forecast errors directly protects both profit and the planet.",
        font_size=13.5,
        bold=True,
        color=C_TEAL,
        valign=MSO_ANCHOR.MIDDLE,
    )
    add_footer(s3, 3, total)
    set_notes(
        s3,
        "[TIME: 1:15]\n"
        "KEY POINTS:\n"
        "• Grocery retail runs on thin margins—often just 1% to 3%.\n"
        "• That means forecasting isn't an academic exercise; it touches three core pillars:\n"
        "  1. Customers: keeping staples on the shelf during peak demand.\n"
        "  2. Margins & sustainability: reducing perishable food waste and clearance markdowns.\n"
        "  3. People: giving store managers transparent tools they actually trust and understand.\n"
        "TRANSITION: That's exactly what we built StockWise AI to deliver. Let's look at how it works—in plain English.",
    )

    # ==================================================================
    # SLIDE 4 — OUR SOLUTION (~1:15)
    # ==================================================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(
        s4,
        "The Solution",
        "Meet StockWise AI: From Sales History to Clear Store Decisions",
        "One unified workflow that learns each store's unique rhythm, predicts the next 16 days, and explains every recommendation.",
    )

    steps = [
        ("1", "Learn Real Store Rhythms", "Analyzes 2+ years of daily sales across 53 stores & 14 core grocery categories—learning how weekends, holidays, paydays, and promotions affect each aisle.", C_SLATE),
        ("2", "Forecast 16 Days Ahead", "Predicts daily unit demand for every store and category without peeking into the future, automatically adapting to local store behavior.", C_TEAL),
        ("3", "Build Order Plans", "Turns forecasts into manager-ready order quantities using adjustable safety cushions, target in-stock levels (80%–99%), and stock on hand.", C_AMBER),
        ("4", "Explain & Simulate", "An interactive AI assistant answers \"Why?\" in plain English and lets managers test \"What if we run a promotion?\" before ordering.", C_GREEN),
    ]

    for idx, (num, head, desc, col) in enumerate(steps):
        x = 0.65 + idx * 3.08
        add_rect(s4, x, 1.85, 2.82, 3.65, C_WHITE, C_BORDER)
        # Number circle
        circ = s4.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.24), Inches(2.08), Inches(0.56), Inches(0.56))
        circ.fill.solid()
        circ.fill.fore_color.rgb = col
        circ.line.fill.background()
        tf = circ.text_frame
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = num
        r.font.name = FONT_MAIN
        r.font.size = Pt(18)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

        add_textbox(s4, x + 0.24, 2.80, 2.34, 0.60, head, font_size=15.5, bold=True, color=C_NAVY)
        add_textbox(s4, x + 0.24, 3.45, 2.34, 1.88, desc, font_size=12.2, color=C_INK)

        # Arrow connector between cards
        if idx < 3:
            arr = add_textbox(s4, x + 2.83, 3.35, 0.25, 0.45, "→", font_size=20, bold=True, color=C_MUTED, align=PP_ALIGN.CENTER)

    # Scope strip
    add_rect(s4, 0.65, 5.75, 12.03, 1.05, C_WHITE, C_BORDER)
    scope_items = [
        ("2+ Years", "Historical sales studied\n(Jun 2015 – Jul 2017)"),
        ("53 Stores", "Full retail chain coverage\n(5 store formats, A–E)"),
        ("14 Aisles", "Core daily grocery categories\n(Produce, Dairy, Beverages…)"),
        ("11,872", "Individual store-aisle-day\nforecasts tested rigorously"),
    ]
    for idx, (val, lbl) in enumerate(scope_items):
        x = 0.85 + idx * 2.95
        add_textbox(s4, x, 5.88, 2.75, 0.40, val, font_size=20, bold=True, color=C_TEAL)
        add_textbox(s4, x, 6.26, 2.75, 0.46, lbl, font_size=10.5, color=C_MUTED)

    add_footer(s4, 4, total)
    set_notes(
        s4,
        "[TIME: 1:15]\n"
        "KEY POINTS:\n"
        "• StockWise AI isn't just a spreadsheet model—it's an end-to-end decision assistant in four clear steps:\n"
        "  1. Learn how real shoppers behave across 53 stores and 14 core grocery categories.\n"
        "  2. Forecast daily demand 16 days ahead.\n"
        "  3. Translate those forecasts into practical order quantities tailored to each manager's risk tolerance.\n"
        "  4. Let managers ask 'Why?' and test 'What if?' scenarios interactively.\n"
        "TRANSITION: Before looking at accuracy, let's see what real shopper patterns our system uncovered in the store data.",
    )

    # ==================================================================
    # SLIDE 5 — WHAT DRIVES GROCERY DEMAND (REAL DATA INSIGHTS) (~1:30)
    # ==================================================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(
        s5,
        "Shopper Insights",
        "Shoppers Follow Clear Rhythms—And StockWise AI Learns Them",
        "Two years of historical store data reveal predictable demand swings that flat averages completely miss.",
    )

    add_rect(s5, 0.65, 1.65, 12.03, 4.30, C_WHITE, C_BORDER)
    s5.shapes.add_picture(str(charts["eda_drivers"]), Inches(0.85), Inches(1.78), width=Inches(11.63))

    # 3 crisp insight pills along the bottom
    ins = [
        ("Weekend Surge (+30%)", "Saturday & Sunday sales jump ~30% above Monday–Friday, with Thursday as the quietest day."),
        ("Holidays & Promos (+9–11%)", "Holiday/event days average +9% higher overall—though business-district stores behave very differently!"),
        ("December Peak (+34%)", "Holiday-season grocery demand surges a full third above a typical month."),
    ]
    for idx, (h, b) in enumerate(ins):
        x = 0.65 + idx * 4.10
        add_rect(s5, x, 6.08, 3.83, 0.85, C_WHITE, C_BORDER)
        add_textbox(s5, x + 0.18, 6.14, 3.48, 0.28, h, font_size=11.5, bold=True, color=C_TEAL)
        add_textbox(s5, x + 0.18, 6.40, 3.48, 0.48, b, font_size=10, color=C_MUTED)

    add_footer(s5, 5, total)
    set_notes(
        s5,
        "[TIME: 1:30]\n"
        "KEY POINTS:\n"
        "• Here's what two years of real store history show us.\n"
        "• Left chart: Demand swings dramatically across the week—Thursday is 16% below average, while Sunday is 22% above average. Weekends are roughly 30% busier than weekdays.\n"
        "• Right chart: Holidays, heavy promotions, and December seasonality all create major spikes.\n"
        "• Even more importantly, not every store reacts the same way—which we'll see in a striking real-world example in a moment.\n"
        "TRANSITION: Now let's look at how accurately StockWise AI predicts demand compared to traditional ordering methods.",
    )

    # ==================================================================
    # SLIDE 6 — PROVEN RESULTS (~1:30)
    # ==================================================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(
        s6,
        "Proven Results",
        f"{kpis['wape_reduction_pct']:.0f}% Fewer Forecast Errors Than Traditional Store Rules",
        "Tested on 16 unseen days across all 53 stores and 14 grocery categories (11,872 store-aisle-day forecasts).",
    )

    # 3 Hero KPI cards on top
    top_kpis = [
        (f"−{kpis['wape_reduction_pct']:.1f}%", "Forecast Error Reduction", f"Down from {kpis['baseline_wape_pct']:.1f}% (simple 3-week rule) to {kpis['wape_pct']:.1f}%", C_TEAL),
        (f"{kpis['wape_pct']:.1f}%", "Overall Forecast Error", "Beats flat averages, basic AI, and traditional rules across the board", C_SLATE),
        (f"+{kpis['bias_pct']:.1f}%", "Near-Zero Forecast Bias", "Balanced forecasts—neither systematically starving shelves nor flooding backrooms", C_GREEN),
    ]
    for idx, (val, title, sub, col) in enumerate(top_kpis):
        x = 0.65 + idx * 4.10
        add_rect(s6, x, 1.65, 3.83, 1.32, C_WHITE, C_BORDER)
        add_rect(s6, x, 1.65, 0.10, 1.32, col, radius=False)
        add_textbox(s6, x + 0.25, 1.74, 3.4, 0.50, val, font_size=28, bold=True, color=col)
        add_textbox(s6, x + 0.25, 2.24, 3.4, 0.28, title, font_size=12, bold=True, color=C_NAVY)
        add_textbox(s6, x + 0.25, 2.50, 3.4, 0.42, sub, font_size=9.8, color=C_MUTED)

    # Chart container
    add_rect(s6, 0.65, 3.12, 12.03, 3.80, C_WHITE, C_BORDER)
    s6.shapes.add_picture(str(charts["benchmark_trend"]), Inches(0.85), Inches(3.20), width=Inches(11.63))

    add_footer(s6, 6, total)
    set_notes(
        s6,
        "[TIME: 1:30]\n"
        "KEY POINTS:\n"
        "• To prove this works in the real world, we hid the final 16 days of store data and tested StockWise AI against traditional methods.\n"
        "• Look at the left chart: a flat 28-day average has 20.5% error; a simple 3-week weekday rule has 17.7% error; StockWise AI drops that all the way to 12.2%—a 31% reduction in forecast error.\n"
        "• Look at the right chart: notice how closely our teal dashed line tracks actual daily sales across all 53 stores, especially during the sharp holiday dips where the amber rule-of-thumb overshoots.\n"
        "TRANSITION: Let's zoom in on one of those exact holiday days to see the real operational impact.",
    )

    # ==================================================================
    # SLIDE 7 — REAL-WORLD CASE STUDY (~1:30)
    # ==================================================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(
        s7,
        "Real-World Case Study",
        f"Holiday Spotlight: Preventing {exp_aug11['error_saved_vs_baseline_units']:,.0f} Units of Over-Ordering in One Aisle",
        "Store 1 (Quito business district) · Beverages aisle · Friday, August 11 (Ecuador Independence Day holiday).",
    )

    # Left: Chart card
    add_rect(s7, 0.65, 1.72, 6.75, 4.95, C_WHITE, C_BORDER)
    s7.shapes.add_picture(str(charts["holiday_case"]), Inches(0.82), Inches(2.05), width=Inches(6.40))

    # Right: Storytelling narrative cards
    add_rect(s7, 7.65, 1.72, 5.03, 1.48, C_AMBER_LIGHT, C_AMBER)
    add_textbox(s7, 7.90, 1.85, 4.55, 0.30, "WHAT THE SIMPLE RULE DID WRONG", font_size=10.5, bold=True, color=C_AMBER)
    add_textbox(
        s7,
        7.90,
        2.16,
        4.55,
        0.95,
        f"It averaged the previous 3 Fridays and predicted {exp_aug11['simple_baseline']:,.0f} units—completely unaware that Aug 11 was a national holiday when downtown Quito offices closed.",
        font_size=12.5,
        color=C_INK,
    )

    add_rect(s7, 7.65, 3.38, 5.03, 1.65, C_TEAL_LIGHT, C_TEAL)
    add_textbox(s7, 7.90, 3.51, 4.55, 0.30, "WHAT STOCKWISE AI GOT RIGHT", font_size=10.5, bold=True, color=C_TEAL)
    add_textbox(
        s7,
        7.90,
        3.82,
        4.55,
        1.10,
        f"StockWise AI recognized BOTH the national holiday AND Store 1's historical holiday pattern, dropping its forecast to {exp_aug11['model_forecast']:,.0f} units—right next to actual sales of {exp_aug11['actual_sales']:,.0f}.",
        font_size=12.5,
        color=C_INK,
    )

    add_rect(s7, 7.65, 5.21, 5.03, 1.46, C_WHITE, C_BORDER)
    add_textbox(s7, 7.90, 5.34, 4.55, 0.30, "WHY THIS MATTERS AT CHAIN SCALE", font_size=10.5, bold=True, color=C_NAVY)
    add_textbox(
        s7,
        7.90,
        5.65,
        4.55,
        0.92,
        f"That single prediction prevented ~{exp_aug11['error_saved_vs_baseline_units']:,.0f} units of error in ONE aisle of ONE store. Multiply that across 53 stores and 14 categories every holiday!",
        font_size=12.5,
        color=C_INK,
    )

    add_footer(s7, 7, total)
    set_notes(
        s7,
        "[TIME: 1:30]\n"
        "KEY POINTS:\n"
        "• Here is my favorite concrete example from our validation data.\n"
        "• Friday, August 11 was Independence Day in Ecuador. Store 1 sits in a busy Quito district where commuters stay home on holidays.\n"
        "• A simple 3-week Friday average blindly predicted 2,654 beverages. Actual demand was only 1,006.\n"
        f"• StockWise AI predicted {exp_aug11['model_forecast']:,.0f}—saving over {exp_aug11['error_saved_vs_baseline_units']:,.0f} units of unnecessary over-ordering in just one aisle of one store on one day.\n"
        "• Now imagine scaling that awareness to fresh produce, bakery, and dairy across all 53 stores.\n"
        "TRANSITION: Next, let's see how a busy store manager actually uses this every morning.",
    )

    # ==================================================================
    # SLIDE 8 — BUILT FOR STORE MANAGERS: INTERACTIVE DASHBOARD (~1:15)
    # ==================================================================
    s8 = prs.slides.add_slide(blank_layout)
    add_header(
        s8,
        "Manager Experience",
        "An Interactive Dashboard Designed for Real-World Store Decisions",
        "No spreadsheets or coding required—managers adjust simple business levers and get immediate order guidance.",
    )

    # Left column: 3 Manager Controls
    add_rect(s8, 0.65, 1.72, 4.45, 5.05, C_WHITE, C_BORDER)
    add_textbox(s8, 0.92, 1.94, 3.9, 0.38, "Simple Manager Controls", font_size=16, bold=True, color=C_NAVY)
    add_bullets(
        s8,
        0.92,
        2.44,
        3.9,
        3.15,
        [
            ("Pick Store & Aisle:", "View chain-wide totals or drill into any of the 53 stores and 14 grocery categories."),
            ("Set Days to Cover (1–16):", "Match each store's delivery schedule—whether restocking every 3 days or weekly."),
            ("Choose In-Stock Target:", "Dial between 80% (lean/low waste) and 99% (never run out on staples)."),
            ("Enter Stock on Hand:", "Automatically subtracts current inventory and flags \"Low stock\" alerts."),
        ],
        font_size=12.5,
        space_after=10,
    )
    add_rect(s8, 0.92, 5.75, 3.90, 0.78, C_TEAL_LIGHT, C_TEAL)
    add_textbox(
        s8,
        1.08,
        5.84,
        3.58,
        0.60,
        "Human-in-the-loop by design: Advice for a manager to review & export—never blind automatic ordering.",
        font_size=11,
        bold=True,
        color=C_TEAL,
    )

    # Right column: Real Sample Order Plan Table (Store 1, 7 days, 90% service level, 2d on hand)
    add_rect(s8, 5.35, 1.72, 7.33, 5.05, C_WHITE, C_BORDER)
    add_textbox(s8, 5.62, 1.94, 6.8, 0.36, "Live Output Example — Store 1 Recommended Orders (7 Days)", font_size=15.5, bold=True, color=C_NAVY)
    add_textbox(s8, 5.62, 2.28, 6.8, 0.30, "Assumptions: 7-day coverage · 90% target in-stock level · 2 days stock currently on hand", font_size=10.5, color=C_MUTED)

    top_rows = restock_s1.head(7)
    tbl_shape = s8.shapes.add_table(len(top_rows) + 1, 5, Inches(5.62), Inches(2.70), Inches(6.78), Inches(3.25))
    tbl = tbl_shape.table
    col_widths = [2.05, 1.20, 1.15, 1.25, 1.13]
    for i, w in enumerate(col_widths):
        tbl.columns[i].width = Inches(w)

    headers = ["Product Aisle", "7-Day Demand", "Safety Cushion", "Order Qty", "Status"]
    for c_idx, h in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_SLATE
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT if c_idx < 4 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = h
        r.font.name = FONT_MAIN
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for r_idx, (_, row) in enumerate(top_rows.iterrows(), start=1):
        vals = [
            str(row["family"]),
            f"{int(row['forecast_demand']):,}",
            f"{int(row['safety_stock']):,}",
            f"{int(row['order_quantity']):,}",
            str(row["status"]),
        ]
        bg_row = C_WHITE if r_idx % 2 == 1 else C_BG
        for c_idx, v in enumerate(vals):
            cell = tbl.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C_AMBER_LIGHT if (c_idx == 4 and v == "Low stock") else bg_row
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if c_idx == 0 else PP_ALIGN.RIGHT if c_idx < 4 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = v
            r.font.name = FONT_MAIN
            r.font.size = Pt(10.5)
            r.font.bold = c_idx in (0, 3, 4)
            r.font.color.rgb = C_AMBER if (c_idx == 4 and v == "Low stock") else C_TEAL if c_idx == 3 else C_INK

    add_textbox(
        s8,
        5.62,
        6.10,
        6.8,
        0.52,
        "Order formula:  Forecast Demand  +  Safety Cushion  −  Stock on Hand  =  Recommended Order  (1-click CSV export)",
        font_size=10.5,
        bold=True,
        color=C_MUTED,
    )
    add_footer(s8, 8, total)
    set_notes(
        s8,
        "[TIME: 1:15]\n"
        "KEY POINTS:\n"
        "• Great forecasts only create value if store teams actually use them.\n"
        "• We built an interactive Streamlit dashboard where managers pick their store and aisle, dial in their delivery horizon and target in-stock level, and immediately see a prioritized order table.\n"
        "• Notice the formula at the bottom: Forecast Demand + Safety Cushion minus Stock on Hand.\n"
        "• Importantly, this is decision support—humans review, adjust, and approve final orders.\n"
        "TRANSITION: But what happens when a manager looks at a number and asks, 'Wait—why is it telling me to order this much?' That's where our AI Agent comes in.",
    )

    # ==================================================================
    # SLIDE 9 — OPENING THE BLACK BOX: INTERACTIVE AI AGENT (~1:30)
    # ==================================================================
    s9 = prs.slides.add_slide(blank_layout)
    add_header(
        s9,
        "Explainable AI Agent",
        "Managers Can Ask \"Why?\"—And Test \"What If?\" Before Ordering",
        "Most AI tools act like black boxes. StockWise AI explains every single forecast in plain English with verified math.",
    )

    # Left: Sample Q&A conversation mockup
    add_rect(s9, 0.65, 1.72, 5.70, 5.05, C_WHITE, C_BORDER)
    add_textbox(s9, 0.92, 1.92, 5.15, 0.36, "Plain-English Conversation With the Model", font_size=15, bold=True, color=C_NAVY)

    # User bubble 1
    add_rect(s9, 1.45, 2.40, 4.65, 0.56, C_SLATE, radius=True)
    add_textbox(s9, 1.60, 2.48, 4.38, 0.42, "Manager: \"Why did Store 1 Beverages drop on Aug 11?\"", font_size=11.5, bold=True, color=C_WHITE)

    # AI bubble 1
    add_rect(s9, 0.92, 3.08, 4.95, 1.38, C_TEAL_LIGHT, C_TEAL, radius=True)
    add_textbox(
        s9,
        1.08,
        3.16,
        4.65,
        1.22,
        f"StockWise AI: Aug 11 was Ecuador's Independence Day holiday. Store 1 is in downtown Quito where holiday traffic falls sharply—pulling the forecast down to {exp_aug11['model_forecast']:,.0f} units (vs. {exp_aug11['simple_baseline']:,.0f} from a simple weekly average).",
        font_size=11.2,
        color=C_INK,
    )

    # User bubble 2
    add_rect(s9, 1.45, 4.60, 4.65, 0.56, C_SLATE, radius=True)
    add_textbox(s9, 1.60, 4.68, 4.38, 0.42, "Manager: \"What if we promote 20 items next Friday?\"", font_size=11.5, bold=True, color=C_WHITE)

    # AI bubble 2
    add_rect(s9, 0.92, 5.28, 4.95, 0.92, C_GREEN_LIGHT, C_GREEN, radius=True)
    add_textbox(
        s9,
        1.08,
        5.36,
        4.65,
        0.78,
        "StockWise AI: Runs the live forecasting engine with your scenario and reports the exact expected unit lift—plus a verifiable tool audit trail.",
        font_size=11.2,
        color=C_INK,
    )
    add_textbox(s9, 0.92, 6.32, 5.15, 0.32, "Golden Rule: The AI assistant NEVER invents or guesses numbers.", font_size=10.5, bold=True, color=C_TEAL)

    # Right: Plain-English Driver Chart + What-If callout
    add_rect(s9, 6.60, 1.72, 6.08, 5.05, C_WHITE, C_BORDER)
    s9.shapes.add_picture(str(charts["explain_drivers"]), Inches(6.74), Inches(1.86), width=Inches(5.80))

    add_rect(s9, 6.85, 5.22, 5.58, 1.32, C_BG, C_BORDER)
    add_textbox(s9, 7.05, 5.33, 5.2, 0.30, "HOW THIS BUILDS REAL TEAM ADOPTION", font_size=10.5, bold=True, color=C_NAVY)
    add_bullets(
        s9,
        7.05,
        5.64,
        5.2,
        0.85,
        [
            ("No black box:", "Every forecast breaks down into business drivers managers recognize."),
            ("Works anywhere:", "Built-in local analyst works with zero API cost, or plugs into Gemini / OpenAI."),
        ],
        font_size=11,
        space_after=4,
    )

    add_footer(s9, 9, total)
    set_notes(
        s9,
        "[TIME: 1:30]\n"
        "KEY POINTS:\n"
        "• Many AI projects fail—not because the math is wrong, but because store teams don't trust numbers they can't understand.\n"
        "• StockWise AI solves that with an interactive AI assistant built directly on top of the forecasting model.\n"
        "• Managers can ask plain-English questions—'Why did this forecast drop?' or 'What if we put 20 items on promotion?'—and get exact, audited answers with a clear visual breakdown of what drove the number.\n"
        "• Crucially, the AI never guesses or makes up numbers—every calculation comes from audited tools, with an expandable audit trail.\n"
        "TRANSITION: Building trust also means being honest about what the system does—and doesn't—do today.",
    )

    # ==================================================================
    # SLIDE 10 — TRANSPARENCY, SCOPE & GUARDRAILS (~1:00)
    # ==================================================================
    s10 = prs.slides.add_slide(blank_layout)
    add_header(
        s10,
        "Responsible Design",
        "Honest Guardrails: What StockWise AI Covers Today",
        "Clear boundaries ensure realistic expectations and safe deployment before scaling to automated store systems.",
    )

    guards = [
        ("Category-Level Today", "Forecasts cover 14 high-volume grocery categories (such as Beverages, Dairy, and Produce), not individual barcodes/SKUs yet.", C_SLATE),
        ("Simulated Stock Inputs", "Current stock on hand and delivery lead times are adjustable planning assumptions until connected to live store inventory feeds.", C_AMBER),
        ("Human-in-the-Loop", "Every order quantity is clearly framed as decision support for store managers to review—not unattended auto-ordering.", C_TEAL),
        ("No Unverified AI Math", "The AI assistant is strictly prohibited from freehand arithmetic; every KPI, explanation, and scenario is computed deterministically.", C_GREEN),
    ]
    for idx, (head, body, col) in enumerate(guards):
        row = idx // 2
        col_i = idx % 2
        x = 0.65 + col_i * 6.18
        y = 1.82 + row * 2.38
        add_rect(s10, x, y, 5.85, 2.10, C_WHITE, C_BORDER)
        add_rect(s10, x, y, 0.12, 2.10, col, radius=False)
        add_textbox(s10, x + 0.32, y + 0.28, 5.25, 0.42, head, font_size=17, bold=True, color=col)
        add_textbox(s10, x + 0.32, y + 0.80, 5.25, 1.10, body, font_size=13.5, color=C_INK)

    add_footer(s10, 10, total)
    set_notes(
        s10,
        "[TIME: 1:00]\n"
        "KEY POINTS:\n"
        "• Good leaders want to know both the strengths AND the current limits of a new tool.\n"
        "• Today, StockWise AI operates at the product-category level (14 core grocery aisles), uses simulated stock-on-hand sliders until wired into a live POS/ERP feed, keeps humans in the approval loop, and enforces deterministic math so the AI never hallucinates figures.\n"
        "• Those exact boundaries define our clear roadmap for what comes next.\n"
        "TRANSITION: Let's look at the future implications—both for this retail chain and for the broader industry.",
    )

    # ==================================================================
    # SLIDE 11 — FUTURE IMPLICATIONS & ROADMAP (~1:30)
    # ==================================================================
    s11 = prs.slides.add_slide(blank_layout)
    add_header(
        s11,
        "Future Implications",
        "From Store Pilot to Smarter, Greener Supply Chains",
        "StockWise AI lays the foundation for connected retail operations—with ripple effects far beyond one supermarket chain.",
    )

    phases = [
        (
            "PHASE 1 · NEAR-TERM",
            "Connect Live Store Operations",
            C_TEAL,
            [
                ("Live POS & inventory sync:", "Replace manual stock sliders with real-time shelf and warehouse counts."),
                ("Morning manager briefings:", "Automated daily alerts highlighting top stockout risks and holiday shifts."),
                ("Pilot A/B rollout:", "Measure real reductions in out-of-stocks and spoilage across 5–10 pilot stores."),
            ],
        ),
        (
            "PHASE 2 · MID-TERM",
            "Deeper Retail Intelligence",
            C_SLATE,
            [
                ("Item / SKU-level forecasts:", "Move from 'Dairy' or 'Produce' down to individual high-priority items."),
                ("Weather & local events:", "Capture heatwaves (cold drinks), storms (pantry stock-ups), and local festivals."),
                ("Shelf-life optimization:", "Factor expiration windows directly into fresh-food order quantities."),
            ],
        ),
        (
            "PHASE 3 · LONG-TERM IMPACT",
            "Industry & Sustainability Scale",
            C_GREEN,
            [
                ("Less community food waste:", "Cutting over-ordering upstream reduces landfill waste and carbon footprint."),
                ("Supplier coordination:", "Share 16-day rolling demand forecasts with distributors to smooth deliveries."),
                ("Cross-industry blueprint:", "The same explainable AI + human-in-the-loop pattern transfers to pharmacies, restaurants, and healthcare supplies."),
            ],
        ),
    ]

    for idx, (tag, head, col, pts) in enumerate(phases):
        x = 0.65 + idx * 4.10
        add_rect(s11, x, 1.75, 3.83, 4.95, C_WHITE, C_BORDER)
        add_rect(s11, x, 1.75, 3.83, 0.55, col, radius=False)
        add_textbox(s11, x + 0.22, 1.86, 3.40, 0.34, tag, font_size=11, bold=True, color=C_WHITE)
        add_textbox(s11, x + 0.22, 2.48, 3.40, 0.60, head, font_size=16, bold=True, color=C_NAVY)
        add_bullets(s11, x + 0.22, 3.16, 3.40, 3.35, pts, font_size=12.5, space_after=10)

    add_footer(s11, 11, total)
    set_notes(
        s11,
        "[TIME: 1:30]\n"
        "KEY POINTS:\n"
        "• Where does StockWise AI go from here? We see three clear horizons.\n"
        "• Near-term: connect live POS/inventory feeds and run a controlled pilot across 5–10 stores to measure dollar savings and waste reduction.\n"
        "• Mid-term: expand to individual SKUs, add weather and local event signals, and incorporate shelf-life constraints for fresh perishables.\n"
        "• Long-term: the implications reach beyond grocery profit—meaningful food-waste reduction across communities, smoother distributor logistics, and a repeatable blueprint for pharmacies, restaurants, and hospital supply rooms where running out or expiring both carry high costs.\n"
        "TRANSITION: Let's wrap up with the three key takeaways before opening the floor for a live look and Q&A.",
    )

    # ==================================================================
    # SLIDE 12 — KEY TAKEAWAYS & Q&A (~1:00)
    # ==================================================================
    s12 = prs.slides.add_slide(blank_layout)
    set_slide_bg(s12, C_NAVY)
    add_rect(s12, 0, 0, 13.333, 0.10, C_TEAL, radius=False)

    add_textbox(s12, 0.80, 0.70, 11.7, 0.42, "KEY TAKEAWAYS", font_size=11.5, bold=True, color=RGBColor(0x5E, 0xEA, 0xD4))
    add_textbox(
        s12,
        0.80,
        1.12,
        11.7,
        0.70,
        "Smarter Forecasting. Clearer Explanations. Better Grocery Operations.",
        font_size=28,
        bold=True,
        color=C_WHITE,
    )

    takeaways = [
        ("The Problem Solved", "Replaces blind rules of thumb that cause empty shelves on busy days and spoiled food on quiet or holiday days.", C_TEAL),
        ("The Proven Result", f"Cuts forecast error by {kpis['wape_reduction_pct']:.0f}% across 53 stores and 14 grocery aisles—preventing massive holiday miscalculations.", C_AMBER),
        ("The Human Advantage", "Pairs an interactive dashboard with a plain-English AI assistant so store teams understand 'why' and test 'what if' before ordering.", C_GREEN),
    ]
    for idx, (head, desc, col) in enumerate(takeaways):
        x = 0.80 + idx * 4.00
        add_rect(s12, x, 2.20, 3.72, 2.75, C_SLATE, border_color=RGBColor(0x33, 0x52, 0x75), radius=True)
        add_rect(s12, x, 2.20, 3.72, 0.10, col, radius=False)
        add_textbox(s12, x + 0.25, 2.48, 3.22, 0.45, head, font_size=17, bold=True, color=C_WHITE)
        add_textbox(s12, x + 0.25, 3.05, 3.22, 1.70, desc, font_size=13.5, color=RGBColor(0xCB, 0xD5, 0xE1))

    # Live Demo & Q&A Callout
    add_rect(s12, 0.80, 5.38, 11.73, 1.25, RGBColor(0x11, 0x3D, 0x42), border_color=C_TEAL, radius=True)
    add_textbox(s12, 1.15, 5.55, 7.8, 0.42, "Thank You  —  Questions & Live Dashboard Demo", font_size=20, bold=True, color=C_WHITE)
    add_textbox(
        s12,
        1.15,
        6.02,
        11.0,
        0.42,
        "Ask us to inspect any store, explore a holiday prediction, or run a live \"What-If\" promotion test right now!",
        font_size=13,
        color=RGBColor(0x99, 0xF6, 0xE4),
    )

    add_footer(s12, 12, total, dark=True)
    set_notes(
        s12,
        "[TIME: 1:00 + Q&A / Live Demo]\n"
        "CLOSING:\n"
        "• To leave you with three ideas:\n"
        "  1. Grocery ordering is a high-stakes daily balancing act between empty shelves and spoiled food.\n"
        "  2. StockWise AI cuts forecast error by over 30% compared to traditional store rules—especially when holidays and promotions hit.\n"
        "  3. Most importantly, it doesn't ask managers to trust a black box: it shows its work in plain English and lets teams test 'what-if' scenarios before placing an order.\n"
        "• Thank you! I'd love to answer your questions—or pull up our live interactive dashboard and test any store or scenario together.",
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(str(PPTX_PATH))
    print(f"Saved presentation: {PPTX_PATH} ({len(prs.slides)} slides, {PPTX_PATH.stat().st_size:,} bytes)")
    return PPTX_PATH


if __name__ == "__main__":
    build_presentation()

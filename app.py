"""StockWise AI — Interactive Grocery Demand Dashboard & Explainable AI Agent.

Run with:
    streamlit run app.py
"""
from __future__ import annotations

import os
from html import escape

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from src.agent import StockwiseAgent
from src.analytics import StockwiseDataStore, load_datastore
from src.charts import (
    chart_actual_vs_forecast,
    chart_eda_family_totals,
    chart_eda_index_bars,
    chart_eda_trend,
    chart_error_by_family,
    chart_global_shap_importance,
    chart_model_comparison_single_day,
    chart_shap_drivers,
    chart_weekday_pattern,
)
from src.config import MONTH_NAMES, SERVICE_LEVELS, WEEKDAY_NAMES

load_dotenv()

st.set_page_config(
    page_title="StockWise AI — Grocery Demand Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------
# Custom Styling (faithful to Grocery Demand Dashboard aesthetic)
# ------------------------------------------------------------------
st.markdown(
    """
<style>
:root {
  --sw-accent: #0b7a75;
  --sw-actual: #25405f;
  --sw-base: #c58b1b;
  --sw-good: #15803d;
  --sw-bad: #b91c1c;
  --sw-warn-bg: #fef3c7;
  --sw-warn-ink: #92400e;
  --sw-ok-bg: #dcfce7;
  --sw-ok-ink: #166534;
}
.sw-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 10px 14px;
  margin-bottom: 6px;
}
.sw-header h1 {
  font-size: 1.75rem;
  font-weight: 700;
  margin: 0;
  letter-spacing: -0.02em;
}
.sw-badge {
  font-size: 0.74rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 99px;
  background: var(--sw-ok-bg);
  color: var(--sw-ok-ink);
}
.sw-badge-accent {
  font-size: 0.74rem;
  font-weight: 600;
  padding: 3px 10px;
  border-radius: 99px;
  background: rgba(11, 122, 117, 0.14);
  color: var(--sw-accent);
}
.sw-sub {
  color: #64748b;
  font-size: 0.9rem;
  margin-bottom: 14px;
}
.sw-kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 12px;
  margin-bottom: 16px;
}
.sw-kpi {
  background: var(--secondary-background-color);
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-radius: 12px;
  padding: 14px 16px;
}
.sw-kpi small {
  display: block;
  font-size: 0.7rem;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: #64748b;
}
.sw-kpi b {
  display: block;
  font-size: 1.6rem;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
  margin: 2px 0;
}
.sw-kpi span {
  font-size: 0.78rem;
  color: #64748b;
}
.sw-good { color: var(--sw-good) !important; }
.sw-bad { color: var(--sw-bad) !important; }
.sw-pill {
  display: inline-block;
  font-size: 0.74rem;
  font-weight: 600;
  padding: 2px 9px;
  border-radius: 99px;
}
.sw-pill-low { background: var(--sw-warn-bg); color: var(--sw-warn-ink); }
.sw-pill-ok { background: var(--sw-ok-bg); color: var(--sw-ok-ink); }
.sw-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
  font-variant-numeric: tabular-nums;
}
.sw-table th, .sw-table td {
  padding: 9px 10px;
  border-bottom: 1px solid rgba(148, 163, 184, 0.24);
  text-align: right;
  white-space: nowrap;
}
.sw-table th {
  font-size: 0.72rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #64748b;
  font-weight: 600;
}
.sw-table th:first-child, .sw-table td:first-child { text-align: left; }
.sw-ob {
  display: inline-block;
  height: 8px;
  border-radius: 4px;
  background: var(--sw-accent);
  vertical-align: middle;
  margin-right: 8px;
  opacity: 0.88;
}
.sw-foot {
  color: #64748b;
  font-size: 0.8rem;
  margin-top: 8px;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading forecasts, model, and TreeSHAP artifacts...")
def get_datastore() -> StockwiseDataStore:
    return load_datastore()


def fmt_int(n: float) -> str:
    return f"{round(n):,}"


def fmt_pct(n: float) -> str:
    return f"{n * 100:.1f}%"


def fmt_idx_delta(ratio_minus_one: float) -> str:
    r = round(ratio_minus_one * 100)
    sign = "+" if r > 0 else ("−" if r < 0 else "")
    return f"{sign}{abs(r)}%"


def render_kpi_strip(kpis: dict) -> None:
    bias = kpis["bias"]
    bias_cls = "sw-bad" if bias < -0.02 else ""
    cards = [
        ("Forecast units", fmt_int(kpis["forecast_units"]), f"Actual: {fmt_int(kpis['actual_units'])}", ""),
        ("Actual units", fmt_int(kpis["actual_units"]), "Over the forecast window", ""),
        (
            "Error (WAPE)",
            f"{kpis['wape_pct']:.1f}%",
            f"Baseline: {kpis['baseline_wape_pct']:.1f}%" if kpis["baseline_wape_pct"] is not None else "Lower is better",
            "",
        ),
        (
            "Bias",
            f"{'+' if bias >= 0 else ''}{kpis['bias_pct']:.1f}%",
            "Under-forecasting risks stockouts" if bias < 0 else "Over-forecasting risks waste",
            bias_cls,
        ),
    ]
    if kpis["wape_reduction_pct"] is not None:
        imp = kpis["wape_reduction_pct"]
        cards.append(
            (
                "Vs. simple baseline",
                f"{'−' if imp >= 0 else '+'}{abs(imp):.1f}%",
                "Error reduction vs. baseline" if imp >= 0 else "Model is worse than baseline",
                "sw-good" if imp >= 0 else "sw-bad",
            )
        )

    html_cards = "".join(
        f'<div class="sw-kpi"><small>{escape(title)}</small>'
        f'<b class="{cls}">{escape(val)}</b>'
        f'<span>{escape(sub)}</span></div>'
        for title, val, sub, cls in cards
    )
    st.markdown(f'<div class="sw-kpi-grid">{html_cards}</div>', unsafe_allow_html=True)


def render_restock_html_table(restock_df: pd.DataFrame) -> None:
    if len(restock_df) == 0:
        st.info("No restock rows for this selection.")
        return
    mx = max(int(restock_df["order_quantity"].max()), 1)
    rows_html = []
    for _, r in restock_df.iterrows():
        bar_w = round(int(r["order_quantity"]) / mx * 72)
        is_low = r["status"] == "Low stock"
        pill_cls = "sw-pill-low" if is_low else "sw-pill-ok"
        rows_html.append(
            f"<tr>"
            f"<td>{escape(str(r['family']))}</td>"
            f"<td>{int(r['forecast_demand']):,}</td>"
            f"<td>{int(r['safety_stock']):,}</td>"
            f"<td>{int(r['stock_on_hand']):,}</td>"
            f"<td><span class='sw-ob' style='width:{bar_w}px'></span><b>{int(r['order_quantity']):,}</b></td>"
            f"<td><span class='sw-pill {pill_cls}'>{escape(str(r['status']))}</span></td>"
            f"</tr>"
        )
    table_html = (
        "<div style='overflow-x:auto'><table class='sw-table'>"
        "<thead><tr>"
        "<th>Family</th><th>Forecast demand</th><th>Safety stock</th>"
        "<th>Stock on hand</th><th>Order quantity</th><th>Status</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)


def main() -> None:
    store = get_datastore()
    agent = StockwiseAgent(store)

    # ------------------------------------------------------------------
    # Sidebar: Filters, Restock Assumptions, AI Agent Settings
    # ------------------------------------------------------------------
    with st.sidebar:
        st.markdown("### Filters")
        store_options = ["All stores"] + [store.store_label(s) for s in store.stores]
        store_map = {"All stores": None} | {store.store_label(s): s for s in store.stores}
        selected_store_label = st.selectbox("Store", options=store_options, index=0)
        selected_store = store_map[selected_store_label]

        family_options = ["All families"] + store.families
        selected_family_label = st.selectbox("Product family", options=family_options, index=0)
        selected_family = None if selected_family_label == "All families" else selected_family_label

        st.divider()
        st.markdown("### Restock assumptions")
        days_to_cover = st.slider("Days to cover", min_value=1, max_value=16, value=7, step=1)
        service_level = st.segmented_control(
            "Service level",
            options=list(SERVICE_LEVELS.keys()),
            default="90%",
            selection_mode="single",
        ) or "90%"
        stock_on_hand_days = st.slider(
            "Stock on hand (days of demand)",
            min_value=0.0,
            max_value=7.0,
            value=2.0,
            step=0.5,
        )

        st.divider()
        st.markdown("### AI Agent engine")
        provider_ui = st.selectbox(
            "Provider",
            options=["Built-in Analyst (No API Key)", "Google Gemini", "OpenAI"],
            index=0,
            help="Built-in Analyst uses the exact same deterministic Python tools & TreeSHAP engine with zero API cost. Choose Gemini or OpenAI for free-form LLM reasoning.",
        )
        provider_key = {
            "Built-in Analyst (No API Key)": "local",
            "Google Gemini": "gemini",
            "OpenAI": "openai",
        }[provider_ui]

        api_key = ""
        llm_model = ""
        if provider_key == "gemini":
            default_gemini = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
            api_key = st.text_input("Gemini API Key", value=default_gemini, type="password")
            llm_model = st.selectbox("Gemini Model", ["gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash"], index=0)
        elif provider_key == "openai":
            default_openai = os.getenv("OPENAI_API_KEY") or ""
            api_key = st.text_input("OpenAI API Key", value=default_openai, type="password")
            llm_model = st.selectbox("OpenAI Model", ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"], index=0)

        if store.has_shap and store.has_model:
            st.success("LightGBM model + TreeSHAP loaded", icon="✅")
        else:
            st.warning("Running in forecast-only mode. Run `python -m src.train_model` to enable TreeSHAP & What-If.", icon="⚠️")

    # ------------------------------------------------------------------
    # Header
    # ------------------------------------------------------------------
    st.markdown(
        f"""
<div class="sw-header">
  <h1>Grocery demand dashboard</h1>
  <span class="sw-badge">Backtest</span>
  <span class="sw-badge-accent">Time-Series LightGBM · 22 Features</span>
</div>
<div class="sw-sub">
  Forecast window: <b>{store.dates[0]}</b> to <b>{store.dates[-1]}</b> ·
  {len(store.stores)} stores · {len(store.families)} core grocery families
</div>
""",
        unsafe_allow_html=True,
    )

    tab_forecast, tab_eda, tab_explain, tab_agent = st.tabs(
        ["📈 Forecast", "🔍 Explore data", "🧠 Explain predictions & What-If", "🤖 AI Agent"]
    )

    # ==================================================================
    # TAB 1: FORECAST (Full Streamlit port of dashboard_final.html)
    # ==================================================================
    with tab_forecast:
        kpis = store.compute_kpis(store_nbr=selected_store, family=selected_family)
        if "error" in kpis:
            st.error(kpis["error"])
        else:
            render_kpi_strip(kpis)

            # Main line chart: Actual vs Forecast vs Simple Baseline
            daily_df = store.daily_series(store_nbr=selected_store, family=selected_family)
            st.subheader(f"{selected_store_label} · {selected_family_label}: actual vs. forecast")
            st.caption("Hover the chart to compare Actual, LightGBM Forecast, and 3-week Weekday Baseline on each day.")
            st.plotly_chart(chart_actual_vs_forecast(daily_df), width="stretch")

            # Two-column charts: Error by Family + Weekday Pattern
            col_fam, col_wk = st.columns(2, gap="medium")
            with col_fam:
                st.subheader("Error by family")
                st.caption("WAPE, lower is better. Amber tick = simple baseline. Follows the store filter.")
                fam_df = store.family_error_breakdown(store_nbr=selected_store)
                st.plotly_chart(chart_error_by_family(fam_df), width="stretch")

            with col_wk:
                st.subheader("Weekday pattern")
                st.caption("Total actual vs. forecast units by day of week over the 16-day window.")
                wk_df = store.weekday_breakdown(store_nbr=selected_store, family=selected_family)
                st.plotly_chart(chart_weekday_pattern(wk_df), width="stretch")

            # Recommended Order Quantities table
            st.subheader("Recommended order quantities")
            st.caption(
                f"order = forecast demand + safety stock − assumed stock on hand · "
                f"{days_to_cover} days to cover · {service_level} service level (z={SERVICE_LEVELS[service_level]}) · "
                f"{stock_on_hand_days:g} days stock on hand. Advice for a manager to review, not automatic orders. Follows the store filter."
            )
            restock_df = store.compute_restock_table(
                store_nbr=selected_store,
                days_to_cover=days_to_cover,
                service_level=service_level,
                stock_on_hand_days=stock_on_hand_days,
            )
            render_restock_html_table(restock_df)

            dl_col1, dl_col2 = st.columns([1, 4])
            with dl_col1:
                st.download_button(
                    label="⬇️ Download order plan CSV",
                    data=restock_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"restock_plan_{selected_store or 'all_stores'}_{days_to_cover}d.csv",
                    mime="text/csv",
                )

            # Expandable 6-model benchmark & global feature importance
            if store.metadata:
                with st.expander("📊 Model benchmark & global feature importances (from InventoryPrediction.ipynb)"):
                    b_col1, b_col2 = st.columns([1.05, 1.15], gap="medium")
                    with b_col1:
                        st.markdown("**Validation benchmark (11,872 store-family-days)**")
                        bench_df = pd.DataFrame(store.metadata["benchmarks"])
                        bench_df["WAPE"] = (bench_df["wape"] * 100).map(lambda x: f"{x:.2f}%")
                        bench_df["Bias"] = (bench_df["bias"] * 100).map(lambda x: f"{x:+.2f}%")
                        bench_df["RMSLE"] = bench_df["rmsle"].map(lambda x: f"{x:.4f}")
                        st.dataframe(
                            bench_df[["model", "RMSLE", "WAPE", "Bias"]].rename(columns={"model": "Model"}),
                            hide_index=True,
                            width="stretch",
                        )
                    with b_col2:
                        st.markdown("**Top global drivers (exact mean |TreeSHAP|)**")
                        st.plotly_chart(chart_global_shap_importance(store.metadata), width="stretch")

            st.markdown(
                "<div class='sw-foot'>Stock levels and lead times are simulated assumptions. "
                "Sales are reported per product family, not per item. Safety stock uses errors from "
                "the same window it is applied to, so it is slightly optimistic.</div>",
                unsafe_allow_html=True,
            )

    # ==================================================================
    # TAB 2: EXPLORE DATA (EDA — Full Streamlit port of dashboard_final.html)
    # ==================================================================
    with tab_eda:
        eda = store.eda
        if not eda:
            st.warning("No exploration data (`data/eda.json`) found.")
        else:
            st.subheader("Total daily sales over time")
            st.caption("Training period only (before the forecast window). Totals include stores that opened during this time.")
            st.plotly_chart(chart_eda_trend(eda), width="stretch")

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                wk = eda["weekday"]
                wkend = (wk[5] + wk[6]) / 2.0
                wkdy = sum(wk[:5]) / 5.0
                st.subheader("Weekday pattern")
                st.caption(f"Weekend days sell about {fmt_idx_delta(wkend / wkdy - 1)} compared with weekdays. 1.0 = a typical day.")
                st.plotly_chart(chart_eda_index_bars(WEEKDAY_NAMES, wk, ref=1.0), width="stretch")
            with c2:
                st.subheader("Monthly pattern")
                st.caption("Index vs. each series' own average. Only about two years of history, so treat this as a hint.")
                st.plotly_chart(chart_eda_index_bars(MONTH_NAMES, eda["month"], ref=1.0), width="stretch")

            c3, c4 = st.columns(2, gap="medium")
            with c3:
                pv = eda["promo"]["values"]
                st.subheader("Promotions")
                st.caption(
                    f"Sales index by number of items on promotion, compared within the same month. "
                    f"Heaviest promotion days vs. none: {fmt_idx_delta(pv[-1] / pv[0] - 1)}. Association only."
                )
                st.plotly_chart(chart_eda_index_bars(eda["promo"]["labels"], pv, ref=1.0), width="stretch")
            with c4:
                dv = eda["daytype"]["values"]
                st.subheader("Holidays and paydays")
                st.caption(
                    f"Compared with normal days: holiday/event days {fmt_idx_delta(dv[1] / dv[0] - 1)}, "
                    f"paydays {fmt_idx_delta(dv[2] / dv[0] - 1)}."
                )
                st.plotly_chart(chart_eda_index_bars(eda["daytype"]["labels"], dv, ref=1.0), width="stretch")

            c5, c6 = st.columns(2, gap="medium")
            with c5:
                st.subheader("Sales by family")
                st.caption("Total units over the training period.")
                st.plotly_chart(chart_eda_family_totals(eda), width="stretch")
            with c6:
                st.subheader("Store type")
                st.caption("Average daily units per store.")
                st.plotly_chart(
                    chart_eda_index_bars(eda["store_type"]["labels"], eda["store_type"]["values"], ref=None),
                    width="stretch",
                )

            st.markdown(
                "<div class='sw-foot'>Exploration uses the training period only. These are associations, not proven causes: "
                "promotions, for example, also became more common over time. Index charts compare each store-family with "
                "its own average, where 1.0 is a typical day.</div>",
                unsafe_allow_html=True,
            )

    # ==================================================================
    # TAB 3: EXPLAIN PREDICTIONS & LIVE WHAT-IF SIMULATOR
    # ==================================================================
    with tab_explain:
        if not store.has_shap:
            st.warning(
                "Exact TreeSHAP explanations require the trained model artifacts. "
                "Run `python -m src.train_model` in the project folder to generate `artifacts/val_features_and_shap.parquet` and `artifacts/ts_model.joblib`."
            )
        else:
            st.subheader("Inspect why the LightGBM model made any prediction")
            st.caption(
                "Uses LightGBM's exact native TreeSHAP (`pred_contrib=True`) on the 22-feature Time-Series model. "
                "Pick any standout case below or choose any Store, Product Family, and Date."
            )

            # Session state defaults for inspector
            if "exp_store" not in st.session_state:
                st.session_state["exp_store"] = selected_store or 1
            if "exp_family" not in st.session_state:
                st.session_state["exp_family"] = selected_family or "BEVERAGES"
            if "exp_date" not in st.session_state:
                st.session_state["exp_date"] = "2017-08-11"

            # Quick-jump standout buttons
            pcol1, pcol2, pcol3, pcol4 = st.columns(4)
            with pcol1:
                if st.button("🎉 Holiday win (Store 1 · Aug 11)", width="stretch"):
                    st.session_state["exp_store"] = 1
                    st.session_state["exp_family"] = "BEVERAGES"
                    st.session_state["exp_date"] = "2017-08-11"
            with pcol2:
                if st.button("🏆 Biggest win vs. baseline", width="stretch"):
                    top_win = store.find_notable_predictions(selected_store, selected_family, mode="biggest_wins_vs_baseline", top_n=1)
                    if top_win:
                        st.session_state["exp_store"] = top_win[0]["store_nbr"]
                        st.session_state["exp_family"] = top_win[0]["family"]
                        st.session_state["exp_date"] = top_win[0]["date"]
            with pcol3:
                if st.button("⚠️ Largest forecast miss", width="stretch"):
                    top_err = store.find_notable_predictions(selected_store, selected_family, mode="largest_errors", top_n=1)
                    if top_err:
                        st.session_state["exp_store"] = top_err[0]["store_nbr"]
                        st.session_state["exp_family"] = top_err[0]["family"]
                        st.session_state["exp_date"] = top_err[0]["date"]
            with pcol4:
                if st.button("📉 Biggest stockout risk", width="stretch"):
                    top_under = store.find_notable_predictions(selected_store, selected_family, mode="underforecasts", top_n=1)
                    if top_under:
                        st.session_state["exp_store"] = top_under[0]["store_nbr"]
                        st.session_state["exp_family"] = top_under[0]["family"]
                        st.session_state["exp_date"] = top_under[0]["date"]

            sc1, sc2, sc3 = st.columns(3)
            with sc1:
                exp_store = st.selectbox(
                    "Store to inspect",
                    options=store.stores,
                    index=store.stores.index(st.session_state["exp_store"]),
                    format_func=store.store_label,
                    key="exp_store_select",
                )
                st.session_state["exp_store"] = exp_store
            with sc2:
                exp_family = st.selectbox(
                    "Family to inspect",
                    options=store.families,
                    index=store.families.index(st.session_state["exp_family"]),
                    key="exp_family_select",
                )
                st.session_state["exp_family"] = exp_family
            with sc3:
                exp_date = st.selectbox(
                    "Date to inspect",
                    options=store.dates,
                    index=store.dates.index(st.session_state["exp_date"]),
                    key="exp_date_select",
                )
                st.session_state["exp_date"] = exp_date

            exp = store.explain_prediction(exp_store, exp_family, exp_date)
            if "error" in exp:
                st.error(exp["error"])
            else:
                if exp.get("holiday_desc"):
                    st.info(
                        f"**Holiday / Event on {exp['date']} ({exp['weekday']}):** {exp['holiday_desc']} · "
                        f"Store {exp['store_nbr']} is in **{exp['city']}, {exp['state']}** (Type **{exp['store_type']}**, Cluster {exp['cluster']}).",
                        icon="📅",
                    )
                else:
                    st.caption(
                        f"Store {exp['store_nbr']} · **{exp['city']}, {exp['state']}** (Type **{exp['store_type']}**, Cluster {exp['cluster']}) · "
                        f"**{exp['date']} ({exp['weekday']})** · Regular day"
                    )

                # Metric strip for single prediction
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Actual sales", f"{exp['actual_sales']:,.1f} u")
                m2.metric(
                    "Time-Series LGBM",
                    f"{exp['model_forecast']:,.1f} u",
                    delta=f"{exp['forecast_error_units']:+,.1f} u ({exp['forecast_error_pct']:+.1f}%)"
                    if exp["forecast_error_pct"] is not None
                    else None,
                    delta_color="off",
                )
                m3.metric("Simple baseline (3-wk avg)", f"{exp['simple_baseline']:,.1f} u")
                saved = exp["error_saved_vs_baseline_units"]
                m4.metric(
                    "Vs. simple baseline",
                    "Beat baseline" if exp["model_beat_baseline"] else "Trailed baseline",
                    delta=f"{saved:+,.1f} u error saved",
                )

                # SHAP drivers + 4-model comparison
                sh_col1, sh_col2 = st.columns([1.45, 1.0], gap="medium")
                with sh_col1:
                    st.markdown("**Exact TreeSHAP feature contributions (why the model predicted this value)**")
                    st.caption(
                        f"Starts from global model average `{exp['shap_base_units']:,.1f}` units (`log1p={exp['shap_base_log']:.2f}`). "
                        f"Teal pushes forecast UP; red pushes forecast DOWN."
                    )
                    st.plotly_chart(chart_shap_drivers(exp, top_n=12), width="stretch")

                with sh_col2:
                    st.markdown("**Model comparison on this exact day**")
                    st.plotly_chart(chart_model_comparison_single_day(exp), width="stretch")

                    st.markdown("**Net effect by feature group**")
                    grp_df = pd.DataFrame(exp["group_summary"]).rename(
                        columns={
                            "group": "Feature group",
                            "pct_lift": "Net % lift",
                            "approx_unit_impact": "Approx. unit impact",
                        }
                    )
                    grp_df["Net % lift"] = grp_df["Net % lift"].map(lambda v: f"{v:+.1f}%")
                    grp_df["Approx. unit impact"] = grp_df["Approx. unit impact"].map(lambda v: f"{v:+,.0f}")
                    st.dataframe(grp_df[["Feature group", "Net % lift", "Approx. unit impact"]], hide_index=True, width="stretch")

                with st.expander("📋 View all 22 feature values & exact TreeSHAP attributions"):
                    full_df = pd.DataFrame(exp["all_contributions"])
                    full_df["value"] = full_df["value"].astype(str)
                    st.dataframe(
                        full_df[["label", "feature", "group", "value", "pct_lift", "approx_unit_impact", "shap_log"]].rename(
                            columns={
                                "label": "Feature",
                                "feature": "Column",
                                "group": "Group",
                                "value": "Observed Value",
                                "pct_lift": "% Lift",
                                "approx_unit_impact": "Approx. Units",
                                "shap_log": "SHAP (log1p)",
                            }
                        ),
                        hide_index=True,
                        width="stretch",
                    )

                # Live Counterfactual What-If Simulator
                st.divider()
                st.subheader("🎛️ Live What-If Simulator (runs the real trained LightGBM model)")
                st.caption(
                    "Adjust promotions, holiday/payday flags, or recent sales history to test how the trained LightGBM model reacts."
                )
                ctx = exp["key_context"]
                wc1, wc2, wc3, wc4 = st.columns(4)
                with wc1:
                    wi_promo = st.number_input(
                        "Items on promotion today",
                        min_value=0,
                        max_value=500,
                        value=int(ctx["onpromotion"]),
                        step=1,
                        key=f"wi_promo_{exp_store}_{exp_family}_{exp_date}",
                    )
                with wc2:
                    wi_holiday = st.checkbox(
                        "Holiday / event day (`any_holiday`)",
                        value=bool(ctx["any_holiday"]),
                        key=f"wi_hol_{exp_store}_{exp_family}_{exp_date}",
                    )
                    wi_payday = st.checkbox(
                        "Ecuador payday (`is_payday`)",
                        value=bool(ctx["is_payday"]),
                        key=f"wi_pay_{exp_store}_{exp_family}_{exp_date}",
                    )
                with wc3:
                    wi_lag16 = st.number_input(
                        "Sales 16 days ago (`sales_lag_16`)",
                        min_value=0.0,
                        max_value=100000.0,
                        value=float(ctx["sales_lag_16"]),
                        step=float(max(1.0, round(float(ctx["sales_lag_16"]) * 0.05))),
                        key=f"wi_lag16_{exp_store}_{exp_family}_{exp_date}",
                    )
                with wc4:
                    wi_roll7 = st.number_input(
                        "7-day lagged avg (`sales_roll_mean_7`)",
                        min_value=0.0,
                        max_value=100000.0,
                        value=float(ctx["sales_roll_mean_7"]),
                        step=float(max(1.0, round(float(ctx["sales_roll_mean_7"]) * 0.05))),
                        key=f"wi_roll7_{exp_store}_{exp_family}_{exp_date}",
                    )

                overrides = {
                    "onpromotion": int(wi_promo),
                    "any_holiday": int(wi_holiday),
                    "is_payday": int(wi_payday),
                    "sales_lag_16": float(wi_lag16),
                    "sales_roll_mean_7": float(wi_roll7),
                }
                sim = store.simulate_what_if(exp_store, exp_family, exp_date, overrides=overrides)
                if "error" not in sim:
                    rc1, rc2, rc3 = st.columns(3)
                    rc1.metric("Original forecast", f"{sim['original_forecast']:,.1f} u")
                    rc2.metric(
                        "Scenario forecast",
                        f"{sim['scenario_forecast']:,.1f} u",
                        delta=f"{sim['delta_units']:+,.1f} u ({sim['delta_pct']:+.2f}%)",
                    )
                    rc3.metric("Modified features", str(len(sim["applied_changes"])))

                    if sim["top_shap_shifts"]:
                        shift_df = pd.DataFrame(sim["top_shap_shifts"])
                        st.caption("Largest TreeSHAP attribution shifts caused by your scenario:")
                        st.dataframe(
                            shift_df[["label", "feature", "pct_effect", "shap_log_delta"]].rename(
                                columns={
                                    "label": "Feature",
                                    "feature": "Column",
                                    "pct_effect": "Forecast Shift (%)",
                                    "shap_log_delta": "Δ SHAP (log1p)",
                                }
                            ),
                            hide_index=True,
                            width="stretch",
                        )

    # ==================================================================
    # TAB 4: INTERACTIVE AI AGENT
    # ==================================================================
    with tab_agent:
        st.subheader("Ask StockWise AI about the model's predictions")
        st.caption(
            f"Active scope: **{selected_store_label}** · **{selected_family_label}** · "
            f"Restock: **{days_to_cover}d cover / {service_level} / {stock_on_hand_days:g}d on hand** · "
            f"Engine: **{provider_ui}**"
        )

        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = [
                {
                    "role": "assistant",
                    "content": (
                        "Hi! I'm **StockWise AI**, connected directly to your trained **Time-Series LightGBM** model "
                        "(22 features, 53 stores, 14 grocery families, exact TreeSHAP explanations, and live what-if simulator). "
                        "Every number I report is computed by deterministic Python tools—never guessed.\n\n"
                        "Pick a quick question below or ask me anything about forecast accuracy, specific days, "
                        "why the model beat the baseline, what-if promotions/holidays, or reorder quantities!"
                    ),
                    "traces": [],
                    "explain_focus": None,
                }
            ]

        # Dynamic suggested prompts
        st_hint = selected_store or 1
        fam_hint = selected_family or "BEVERAGES"
        suggestions = [
            f"Why did Store {st_hint} {fam_hint} predict what it did on 2017-08-11?",
            "How does this model work and how does it compare to the benchmarks?",
            "Which families have the highest forecast error vs baseline?",
            f"What if Store {st_hint} {fam_hint} on 2017-08-11 was not a holiday?",
            f"Compute our {days_to_cover}-day restock plan at {service_level} service level",
            "Show the biggest wins over the simple baseline",
        ]

        q_cols = st.columns(3)
        queued_prompt: str | None = None
        for idx, s_text in enumerate(suggestions):
            with q_cols[idx % 3]:
                if st.button(s_text, key=f"sugg_{idx}", width="stretch"):
                    queued_prompt = s_text

        # Render conversation history
        for msg_idx, msg in enumerate(st.session_state["chat_messages"]):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

                # Inline TreeSHAP visual if the assistant explained a specific prediction
                focus = msg.get("explain_focus")
                if focus and store.has_shap:
                    exp_inline = store.explain_prediction(focus["store_nbr"], focus["family"], focus["date"])
                    if "error" not in exp_inline:
                        st.plotly_chart(
                            chart_shap_drivers(exp_inline, top_n=8),
                            width="stretch",
                            key=f"chat_shap_{msg_idx}",
                        )

                traces = msg.get("traces") or []
                if traces:
                    with st.expander(f"🔎 Tool-call audit trail ({len(traces)} deterministic call{'s' if len(traces) != 1 else ''})"):
                        for t in traces:
                            st.markdown(f"**`{t['name']}`** — args: `{t['arguments']}`")
                            st.json(t["result"], expanded=False)

        # Chat input
        user_input = st.chat_input("Ask why a forecast spiked/dropped, run a what-if, compare stores, or check reorders...")
        prompt = queued_prompt or user_input

        if prompt:
            st.session_state["chat_messages"].append({"role": "user", "content": prompt, "traces": [], "explain_focus": None})
            dashboard_context = {
                "store_nbr": selected_store,
                "family": selected_family,
                "days_to_cover": days_to_cover,
                "service_level": service_level,
                "stock_on_hand_days": stock_on_hand_days,
            }
            plain_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state["chat_messages"][:-1]
            ]
            with st.spinner("Running model tools & analyzing..."):
                resp = agent.ask(
                    question=prompt,
                    context=dashboard_context,
                    history=plain_history,
                    provider=provider_key,
                    api_key=api_key or None,
                    model_name=llm_model or None,
                )
            st.session_state["chat_messages"].append(
                {
                    "role": "assistant",
                    "content": resp.answer,
                    "traces": [
                        {"name": tr.name, "arguments": tr.arguments, "result": tr.result}
                        for tr in resp.tool_traces
                    ],
                    "explain_focus": resp.explain_focus,
                }
            )
            st.rerun()

        if len(st.session_state["chat_messages"]) > 1:
            if st.button("🧹 Clear conversation"):
                st.session_state.pop("chat_messages", None)
                st.rerun()


if __name__ == "__main__":
    main()

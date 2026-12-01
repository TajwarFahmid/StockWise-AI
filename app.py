"""StockWise AI — Clean 4-Tab Streamlit Dashboard powered directly by agent.py.

Run:
    streamlit run app.py
"""
from __future__ import annotations

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

from agent import SERVICE_LEVELS, StockwiseAgent
from pipeline import WEEKDAY_NAMES

load_dotenv()

st.set_page_config(page_title="StockWise AI — Grocery Demand Dashboard", page_icon="🛒", layout="wide")

COBALT, VERMILION, BLACK, GRID = "#0047AB", "#E63946", "#111111", "rgba(148,163,184,0.25)"
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


@st.cache_resource(show_spinner="Loading model & TreeSHAP artifacts...")
def load_agent() -> StockwiseAgent:
    return StockwiseAgent()


def _clean_fig(fig: go.Figure, h: int = 330) -> go.Figure:
    fig.update_layout(
        height=h,
        margin=dict(l=14, r=14, t=22, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.08, x=0),
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def main() -> None:
    agent = load_agent()

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.markdown("### Filters")
        store_opts = ["All stores"] + [agent.store_label(s) for s in agent.stores]
        store_map = {"All stores": None} | {agent.store_label(s): s for s in agent.stores}
        sel_store_lbl = st.selectbox("Store", store_opts)
        sel_store = store_map[sel_store_lbl]

        fam_opts = ["All families"] + agent.families
        sel_fam_lbl = st.selectbox("Product family", fam_opts)
        sel_fam = None if sel_fam_lbl == "All families" else sel_fam_lbl

        st.divider()
        st.markdown("### Restock assumptions")
        days_to_cover = st.slider("Days to cover", 1, 16, 7)
        service_level = st.segmented_control("Service level", list(SERVICE_LEVELS.keys()), default="90%") or "90%"
        stock_on_hand = st.slider("Stock on hand (days)", 0.0, 7.0, 2.0, 0.5)

        st.divider()
        st.markdown("### AI Agent engine")
        prov_ui = st.selectbox("Provider", ["Built-in Analyst (No API Key)", "Google Gemini", "OpenAI"])
        prov = {"Built-in Analyst (No API Key)": "local", "Google Gemini": "gemini", "OpenAI": "openai"}[prov_ui]
        api_key, llm_model = "", ""
        if prov == "gemini":
            api_key = st.text_input("Gemini API Key", value=os.getenv("GEMINI_API_KEY", ""), type="password")
            llm_model = st.selectbox("Model", ["gemini-2.5-flash", "gemini-2.5-pro"])
        elif prov == "openai":
            api_key = st.text_input("OpenAI API Key", value=os.getenv("OPENAI_API_KEY", ""), type="password")
            llm_model = st.selectbox("Model", ["gpt-4o-mini", "gpt-4o"])

    st.title("StockWise AI — Grocery Demand Dashboard")
    st.caption(f"16-day holdout: **{agent.dates[0]}** to **{agent.dates[-1]}** · **{len(agent.stores)} stores** · **{len(agent.families)} core grocery families**")

    t_fc, t_eda, t_exp, t_ai = st.tabs(["📈 Forecast & Metrics", "🔍 Explore Data (EDA)", "🧠 Explain & What-If", "🤖 AI Agent"])

    # ---------------- Tab 1: Forecast & Easy Metrics ----------------
    with t_fc:
        k = agent.kpis(sel_store, sel_fam)
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Forecast Accuracy", f"{k['forecast_accuracy_pct']:.1f}%", f"Rule: {k['baseline_accuracy_pct']:.1f}%")
        c2.metric("Direct Fill Rate", f"{k['fill_rate_pct']:.1f}%", f"{k['fill_rate_gain_pp']:+.1f} pp vs. rule")
        c3.metric("Avg Daily Miss (MAE)", f"{k['mae_units']:,.1f} u", f"−{k['error_reduction_pct']:.1f}% error")
        c4.metric("Within ±15% Hit Rate", f"{k['within_15_pct_rate']:.1f}%", f"{k['within_15_gain_pp']:+.1f} pp")
        c5.metric("Head-to-Head Win Rate", f"{k['win_rate_vs_baseline_pct']:.1f}%", f"R² = {k['r2']:.3f}")

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Shortage Units (Stockout Risk)", f"{round(k['unmet_demand_units']):,} u", f"Saved {round(k['unmet_demand_saved_units']):,} u")
        r2.metric("Surplus Units (Waste Risk)", f"{round(k['excess_units']):,} u", f"Saved {round(k['excess_units_saved']):,} u")
        r3.metric("Typical % Miss (MdAPE)", f"{k['mdape_pct']:.1f}%", f"Big-Miss RMSE: {k['rmse_units']:,.1f} u")
        r4.metric("Forecast Bias", f"{k['bias_pct']:+.2f}%", f"MASE: {k['mase']:.3f}")

        # Actual vs Forecast line chart
        daily = agent.daily_series(sel_store, sel_fam)
        fig_line = go.Figure()
        fig_line.add_trace(go.Scatter(x=daily["date"], y=daily["sales"], name="Actual", line=dict(color=BLACK, width=2.6)))
        fig_line.add_trace(go.Scatter(x=daily["date"], y=daily["pred"], name="StockWise AI", line=dict(color=COBALT, width=2.6, dash="dash")))
        fig_line.add_trace(go.Scatter(x=daily["date"], y=daily["baseline"], name="Simple 3-Week Rule", line=dict(color=VERMILION, width=2.0, dash="dot")))
        st.subheader(f"{sel_store_lbl} · {sel_fam_lbl}: Actual vs. Forecast")
        st.plotly_chart(_clean_fig(fig_line, 330), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Inventory Risk Prevented vs. Simple Rule")
            fig_ir = go.Figure()
            cats = ["Shortage Units (Stockout)", "Surplus Units (Waste)"]
            fig_ir.add_trace(go.Bar(x=cats, y=[k["baseline_unmet_demand_units"], k["baseline_excess_units"]], name="Simple 3-Week Rule", marker_color=VERMILION))
            fig_ir.add_trace(go.Bar(x=cats, y=[k["unmet_demand_units"], k["excess_units"]], name="StockWise AI", marker_color=COBALT))
            fig_ir.update_layout(barmode="group")
            st.plotly_chart(_clean_fig(fig_ir, 320), width="stretch")
        with col_b:
            st.subheader("Accuracy by Day Type")
            dt_df = agent.day_type_scorecard(sel_store, sel_fam)
            fig_dt = go.Figure()
            fig_dt.add_trace(go.Bar(x=dt_df["segment"], y=dt_df["baseline_accuracy_pct"], name="Simple 3-Week Rule", marker_color=VERMILION))
            fig_dt.add_trace(go.Bar(x=dt_df["segment"], y=dt_df["forecast_accuracy_pct"], name="StockWise AI", marker_color=COBALT))
            fig_dt.update_layout(barmode="group", yaxis_range=[50, 102])
            st.plotly_chart(_clean_fig(fig_dt, 320), width="stretch")

        # Family scorecard & Recommended orders
        st.subheader("Recommended Order Quantities")
        st.caption(f"{days_to_cover} days to cover · {service_level} service level · {stock_on_hand:g} days stock on hand (advice for manager review)")
        plan = agent.restock_plan(sel_store, None, days_to_cover, service_level, stock_on_hand)
        st.dataframe(plan, hide_index=True, width="stretch")
        st.download_button("⬇️ Download Order Plan CSV", plan.to_csv(index=False).encode(), "restock_plan.csv", "text/csv")

        with st.expander("📊 6-Model Benchmark & Product Family Scorecard"):
            bench = pd.DataFrame(agent.summary["benchmarks"])[
                ["model", "forecast_accuracy_pct", "fill_rate_pct", "mae_units", "rmse_units", "mdape_pct", "within_15_pct_rate", "win_rate_vs_baseline_pct", "mase", "r2", "bias_pct"]
            ]
            st.dataframe(bench, hide_index=True, width="stretch")
            fam_sc = agent.family_scorecard(sel_store)[
                ["family", "forecast_accuracy_pct", "fill_rate_pct", "mae_units", "within_15_pct_rate", "unmet_demand_units", "excess_units", "bias_pct"]
            ]
            st.dataframe(fam_sc, hide_index=True, width="stretch")

    # ---------------- Tab 2: EDA ----------------
    with t_eda:
        eda = agent.eda
        st.subheader("Training Period Daily Sales (2015-06-01 to 2017-07-30)")
        vals = pd.Series(eda["daily"]["values"], dtype=float)
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Scatter(x=eda["daily"]["dates"], y=vals, name="Daily Total", line=dict(color=BLACK, width=1.2), opacity=0.55))
        fig_tr.add_trace(go.Scatter(x=eda["daily"]["dates"], y=vals.rolling(28, min_periods=1).mean(), name="28-Day Avg", line=dict(color=COBALT, width=2.5)))
        st.plotly_chart(_clean_fig(fig_tr, 310), width="stretch")

        e1, e2 = st.columns(2)
        with e1:
            st.subheader("Weekday Demand Index (1.0 = Typical Day)")
            fig_w = go.Figure(go.Bar(x=WEEKDAY_NAMES, y=eda["weekday"], marker_color=[COBALT if v >= 1 else BLACK for v in eda["weekday"]]))
            fig_w.add_hline(y=1.0, line_dash="dash", line_color="gray")
            st.plotly_chart(_clean_fig(fig_w, 280), width="stretch")
        with e2:
            st.subheader("Monthly Seasonality Index")
            fig_m = go.Figure(go.Bar(x=MONTH_NAMES, y=eda["month"], marker_color=[COBALT if v >= 1 else BLACK for v in eda["month"]]))
            fig_m.add_hline(y=1.0, line_dash="dash", line_color="gray")
            st.plotly_chart(_clean_fig(fig_m, 280), width="stretch")

        e3, e4 = st.columns(2)
        with e3:
            st.subheader("Promotion Intensity Index")
            fig_p = go.Figure(go.Bar(x=eda["promo"]["labels"], y=eda["promo"]["values"], marker_color=COBALT))
            fig_p.add_hline(y=1.0, line_dash="dash", line_color="gray")
            st.plotly_chart(_clean_fig(fig_p, 280), width="stretch")
        with e4:
            st.subheader("Holidays & Paydays Index")
            fig_h = go.Figure(go.Bar(x=eda["daytype"]["labels"], y=eda["daytype"]["values"], marker_color=[BLACK, VERMILION, COBALT]))
            fig_h.add_hline(y=1.0, line_dash="dash", line_color="gray")
            st.plotly_chart(_clean_fig(fig_h, 280), width="stretch")

    # ---------------- Tab 3: Explain & What-If ----------------
    with t_exp:
        st.subheader("Why did StockWise AI predict this exact number? (Exact TreeSHAP)")
        ec1, ec2, ec3 = st.columns(3)
        exp_st = ec1.selectbox("Store", agent.stores, index=agent.stores.index(sel_store or 1), format_func=agent.store_label)
        exp_fam = ec2.selectbox("Family", agent.families, index=agent.families.index(sel_fam or "BEVERAGES"))
        exp_dt = ec3.selectbox("Date", agent.dates, index=agent.dates.index("2017-08-11"))

        exp = agent.explain_prediction(exp_st, exp_fam, exp_dt)
        if exp.get("holiday_desc"):
            st.info(f"📅 **Holiday / Event:** {exp['holiday_desc']} · Store {exp['store_nbr']} ({exp['city']}, Type {exp['store_type']})")

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Actual Sales", f"{exp['actual_sales']:,.0f} u")
        m2.metric("StockWise AI", f"{exp['model_forecast']:,.0f} u", f"{exp['error_units']:+,.0f} u")
        m3.metric("Simple 3-Week Rule", f"{exp['simple_baseline']:,.0f} u")
        m4.metric("Error Saved vs. Rule", f"{exp['error_saved_vs_baseline']:+,.0f} u")

        top_d = list(reversed(exp["drivers"][:10]))
        fig_sh = go.Figure(
            go.Bar(
                y=[f"{d['label']} ({d['value']})" for d in top_d],
                x=[d["unit_impact"] for d in top_d],
                orientation="h",
                marker_color=[COBALT if d["unit_impact"] >= 0 else VERMILION for d in top_d],
                text=[f"{d['unit_impact']:+,.0f} u" for d in top_d],
                textposition="outside",
            )
        )
        fig_sh.add_vline(x=0, line_color=BLACK)
        st.plotly_chart(_clean_fig(fig_sh, 380), width="stretch")

        st.divider()
        st.subheader("🎛️ Live What-If Simulator (runs the trained LightGBM model)")
        ctx = exp["context"]
        w1, w2, w3 = st.columns(3)
        wi_promo = w1.number_input("Items on promotion", 0, 500, int(ctx["onpromotion"]), step=1)
        wi_hol = w2.checkbox("Holiday / event day", value=bool(ctx["any_holiday"]))
        wi_pay = w2.checkbox("Ecuador payday", value=bool(ctx["is_payday"]))
        wi_lag16 = w3.number_input("Sales 16 days ago", 0.0, 100000.0, float(ctx["sales_lag_16"]), step=float(max(1.0, round(ctx["sales_lag_16"] * 0.05))))
        sim = agent.simulate_what_if(exp_st, exp_fam, exp_dt, onpromotion=wi_promo, any_holiday=int(wi_hol), is_payday=int(wi_pay), sales_lag_16=wi_lag16)
        s1, s2 = st.columns(2)
        s1.metric("Original Forecast", f"{sim['original_forecast']:,.1f} u")
        s2.metric("Scenario Forecast", f"{sim['scenario_forecast']:,.1f} u", f"{sim['delta_units']:+,.1f} u ({sim['delta_pct']:+.2f}%)")

    # ---------------- Tab 4: Interactive AI Agent ----------------
    with t_ai:
        st.subheader("Ask StockWise AI in Plain English")
        st.caption(f"Scope: **{sel_store_lbl}** · **{sel_fam_lbl}** · Engine: **{prov_ui}** (all numbers come from deterministic Python tools)")

        if "messages" not in st.session_state:
            st.session_state["messages"] = [
                {"role": "assistant", "content": "Hi! Ask me about forecast accuracy, fill rate, shortage/surplus units, why a specific day spiked/dropped, or run a live what-if promotion.", "traces": [], "focus": None}
            ]

        prompts = [
            "Show our fill rate, shortage units, excess units, and hit rate",
            f"Why did Store {sel_store or 1} {sel_fam or 'BEVERAGES'} drop on 2017-08-11?",
            "How does accuracy compare on holidays vs. normal weekdays?",
            f"What if Store {sel_store or 1} {sel_fam or 'BEVERAGES'} on 2017-08-11 was not a holiday?",
            "Compare all 6 models",
            f"Compute our {days_to_cover}-day restock plan at {service_level} service level",
        ]
        cols = st.columns(3)
        clicked = None
        for i, txt in enumerate(prompts):
            if cols[i % 3].button(txt, key=f"btn_{i}", width="stretch"):
                clicked = txt

        for i, m in enumerate(st.session_state["messages"]):
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("focus"):
                    f = m["focus"]
                    e = agent.explain_prediction(f["store_nbr"], f["family"], f["date"])
                    td = list(reversed(e["drivers"][:6]))
                    fig_mini = go.Figure(go.Bar(y=[d["label"] for d in td], x=[d["unit_impact"] for d in td], orientation="h", marker_color=[COBALT if d["unit_impact"] >= 0 else VERMILION for d in td]))
                    st.plotly_chart(_clean_fig(fig_mini, 240), width="stretch", key=f"mini_{i}")
                if m.get("traces"):
                    with st.expander(f"🔎 Tool-call audit trail ({len(m['traces'])} deterministic call)"):
                        for tr in m["traces"]:
                            st.markdown(f"**`{tr['name']}`** `{tr['arguments']}`")
                            st.json(tr["result"], expanded=False)

        user_q = st.chat_input("Ask why a forecast changed, run a what-if, compare stores, or check reorders...")
        q = clicked or user_q
        if q:
            st.session_state["messages"].append({"role": "user", "content": q, "traces": [], "focus": None})
            reply = agent.ask(
                q,
                context={"store_nbr": sel_store, "family": sel_fam, "days_to_cover": days_to_cover, "service_level": service_level, "stock_on_hand_days": stock_on_hand},
                provider=prov,
                api_key=api_key or None,
                model_name=llm_model or None,
            )
            st.session_state["messages"].append(
                {
                    "role": "assistant",
                    "content": reply.answer,
                    "traces": [{"name": t.name, "arguments": t.arguments, "result": t.result} for t in reply.traces],
                    "focus": reply.explain_focus,
                }
            )
            st.rerun()


if __name__ == "__main__":
    main()

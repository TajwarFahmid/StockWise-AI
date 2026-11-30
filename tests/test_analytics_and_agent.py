"""Unit tests for StockWise AI deterministic metrics, TreeSHAP reconciliation, what-if simulator, and agent."""
from __future__ import annotations

import math

import pytest

from src.agent import StockwiseAgent
from src.analytics import load_datastore


@pytest.fixture(scope="module")
def store():
    return load_datastore()


@pytest.fixture(scope="module")
def agent(store):
    return StockwiseAgent(store)


def test_datastore_loaded_completely(store):
    assert len(store.forecasts) == 11_872
    assert len(store.stores) == 53
    assert 52 not in store.stores
    assert len(store.families) == 14
    assert store.dates[0] == "2017-07-31"
    assert store.dates[-1] == "2017-08-15"
    assert store.has_shap
    assert store.has_model
    assert store.metadata is not None
    assert "segment_scorecards" in store.metadata


def test_comprehensive_retail_metrics(store):
    kpis = store.compute_kpis()
    # Core accuracy & scale metrics
    assert 85.0 < kpis["forecast_accuracy_pct"] < 90.0
    assert 115.0 < kpis["mae_units"] < 140.0
    assert 290.0 < kpis["rmse_units"] < 340.0
    assert 10.0 < kpis["mdape_pct"] < 14.0
    assert 0.55 < kpis["mase"] < 0.75
    assert kpis["r2"] > 0.95

    # Operational & inventory-risk metrics
    assert kpis["fill_rate_pct"] > 93.5
    assert kpis["fill_rate_gain_pp"] > 2.0
    assert kpis["within_15_pct_rate"] > 58.0
    assert kpis["win_rate_vs_baseline_pct"] > 55.0
    assert kpis["unmet_demand_saved_units"] > 200_000
    assert kpis["excess_units_saved"] > 200_000

    # Accounting identity: unmet + excess == total absolute error
    total_abs_err = kpis["unmet_demand_units"] + kpis["excess_units"]
    expected_abs_err = kpis["wape"] * kpis["actual_units"]
    assert abs(total_abs_err - expected_abs_err) / expected_abs_err < 0.002


def test_day_type_breakdown(store):
    dt = store.day_type_breakdown()
    assert len(dt) == 4
    segments = set(dt["segment"])
    assert "Holidays / Events" in segments
    assert "Normal Weekdays" in segments
    hol = dt[dt["segment"] == "Holidays / Events"].iloc[0]
    assert hol["forecast_accuracy_pct"] > hol["baseline_accuracy_pct"]


def test_restock_formula_exact(store):
    df = store.compute_restock_table(
        store_nbr=1, days_to_cover=7, service_level="90%", stock_on_hand_days=2.0
    )
    assert len(df) == 14
    assert df["order_quantity"].is_monotonic_decreasing
    assert (df["status"] == "Low stock").all()

    df_ok = store.compute_restock_table(
        store_nbr=1, days_to_cover=7, service_level="90%", stock_on_hand_days=4.0
    )
    assert (df_ok["status"] == "OK").all()

    bev = df[df["family"] == "BEVERAGES"].iloc[0]
    expected_safety = 1.28 * bev["daily_error_sd"] * math.sqrt(7)
    assert abs(bev["safety_stock"] - round(expected_safety)) <= 1


def test_shap_reconciles_to_model_prediction(store):
    exp = store.explain_prediction(store_nbr=1, family="BEVERAGES", date="2017-08-11")
    assert "error" not in exp
    assert exp["holiday_desc"] != ""
    assert exp["model_beat_baseline"] is True
    assert exp["error_saved_vs_baseline_units"] > 1000

    shap_sum = sum(c["shap_log"] for c in exp["all_contributions"])
    reconstructed_log = exp["shap_base_log"] + shap_sum
    assert abs(reconstructed_log - exp["pred_log_raw"]) < 1e-3

    unit_sum = sum(c["approx_unit_impact"] for c in exp["all_contributions"])
    expected_unit_delta = exp["model_forecast"] - exp["shap_base_units"]
    assert abs(unit_sum - expected_unit_delta) < 5.0


def test_what_if_holiday_removal_changes_prediction(store):
    sim = store.simulate_what_if(
        store_nbr=1,
        family="BEVERAGES",
        date="2017-08-11",
        overrides={"any_holiday": 0},
    )
    assert "error" not in sim
    assert sim["scenario_forecast"] != sim["original_forecast"]
    assert "any_holiday" in sim["applied_changes"]
    assert len(sim["top_shap_shifts"]) > 0


def test_agent_local_new_metrics_and_tools(agent):
    ctx = {
        "store_nbr": 1,
        "family": "BEVERAGES",
        "days_to_cover": 7,
        "service_level": "90%",
        "stock_on_hand_days": 2.0,
    }

    r_risk = agent.ask("Show our fill rate, shortage units, and hit rate vs simple rule", context=ctx, provider="local")
    assert any(t.name == "get_performance_kpis" for t in r_risk.tool_traces)
    assert "Direct Fill Rate" in r_risk.answer

    r_day = agent.ask("How does accuracy compare on holidays vs normal weekdays?", context=ctx, provider="local")
    assert any(t.name == "get_day_type_performance" for t in r_day.tool_traces)
    assert "Holidays / Events" in r_day.answer

    r_exp = agent.ask("Why did Store 1 BEVERAGES drop on 2017-08-11?", context=ctx, provider="local")
    assert any(t.name == "explain_prediction" for t in r_exp.tool_traces)
    assert r_exp.explain_focus == {"store_nbr": 1, "family": "BEVERAGES", "date": "2017-08-11"}

    r_wi = agent.ask(
        "What if Store 1 BEVERAGES on 2017-08-11 was not a holiday and had 20 items on promotion?",
        context=ctx,
        provider="local",
    )
    assert any(t.name == "simulate_what_if" for t in r_wi.tool_traces)
    assert "Scenario forecast" in r_wi.answer

    r_ord = agent.ask("How much should we order for 10 days at 95% service level?", context=ctx, provider="local")
    assert any(t.name == "compute_restock_plan" for t in r_ord.tool_traces)
    assert "95%" in r_ord.answer

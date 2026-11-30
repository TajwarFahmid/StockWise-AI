"""Unit tests for StockWise AI deterministic analytics, TreeSHAP reconciliation, what-if simulator, and agent."""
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


def test_overall_kpis_match_benchmark(store):
    kpis = store.compute_kpis()
    assert 0.11 < kpis["wape"] < 0.135
    assert 0.17 < kpis["baseline_wape"] < 0.185
    assert kpis["wape_reduction_pct"] > 25.0
    assert 0.24 < kpis["rmsle"] < 0.265


def test_restock_formula_exact(store):
    df = store.compute_restock_table(
        store_nbr=1, days_to_cover=7, service_level="90%", stock_on_hand_days=2.0
    )
    assert len(df) == 14
    assert df["order_quantity"].is_monotonic_decreasing
    # With cover=2 < 7/2=3.5, every row must be flagged Low stock
    assert (df["status"] == "Low stock").all()

    df_ok = store.compute_restock_table(
        store_nbr=1, days_to_cover=7, service_level="90%", stock_on_hand_days=4.0
    )
    assert (df_ok["status"] == "OK").all()

    # Verify exact math on BEVERAGES
    bev = df[df["family"] == "BEVERAGES"].iloc[0]
    expected_safety = 1.28 * bev["daily_error_sd"] * math.sqrt(7)
    assert abs(bev["safety_stock"] - round(expected_safety)) <= 1


def test_shap_reconciles_to_model_prediction(store):
    exp = store.explain_prediction(store_nbr=1, family="BEVERAGES", date="2017-08-11")
    assert "error" not in exp
    assert exp["holiday_desc"] != ""  # Aug 11, 2017 is Primer Grito de Independencia
    assert exp["model_beat_baseline"] is True
    assert exp["error_saved_vs_baseline_units"] > 500

    # Exact TreeSHAP additivity in log1p space: base + sum(shap_i) == pred_log_raw
    shap_sum = sum(c["shap_log"] for c in exp["all_contributions"])
    reconstructed_log = exp["shap_base_log"] + shap_sum
    assert abs(reconstructed_log - exp["pred_log_raw"]) < 1e-3

    # Proportional unit decomposition sums to (model_forecast - shap_base_units)
    unit_sum = sum(c["approx_unit_impact"] for c in exp["all_contributions"])
    expected_unit_delta = exp["model_forecast"] - exp["shap_base_units"]
    assert abs(unit_sum - expected_unit_delta) < 5.0


def test_what_if_holiday_removal_changes_prediction(store):
    # On 2017-08-11 (National Holiday), removing the holiday flag for Store 1 BEVERAGES
    # should meaningfully change the model's prediction.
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


def test_agent_local_explain_and_what_if_and_restock(agent):
    ctx = {
        "store_nbr": 1,
        "family": "BEVERAGES",
        "days_to_cover": 7,
        "service_level": "90%",
        "stock_on_hand_days": 2.0,
    }

    r_exp = agent.ask("Why did Store 1 BEVERAGES drop on 2017-08-11?", context=ctx, provider="local")
    assert any(t.name == "explain_prediction" for t in r_exp.tool_traces)
    assert r_exp.explain_focus == {"store_nbr": 1, "family": "BEVERAGES", "date": "2017-08-11"}
    assert "Primer Grito" in r_exp.answer or "Holiday" in r_exp.answer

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

    r_ov = agent.ask("How does this model work and compare to the benchmarks?", context=ctx, provider="local")
    assert any(t.name == "get_model_overview" for t in r_ov.tool_traces)
    assert "LightGBM time-series" in r_ov.answer

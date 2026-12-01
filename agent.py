"""StockWise AI — Self-Contained Explainable Forecasting Agent & Analytics Engine.

Loads the artifacts produced by `pipeline.py` and provides:
  - Deterministic metrics, family/day-type/store scorecards, and manager order plans
  - Exact LightGBM TreeSHAP explanations for any store-family-date prediction
  - Live What-If counterfactual simulation using the trained LightGBM model
  - Interactive AI Agent (Built-in Deterministic Analyst with zero API key, plus Gemini & OpenAI)

Design rule: The LLM never invents or guesses numbers. Every figure comes from audited Python tools.
"""
from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pipeline import ARTIFACTS_DIR, GROCERY_FAMILIES, TS_FEATURES, WEEKDAY_NAMES, evaluate_predictions

SERVICE_LEVELS: dict[str, float] = {"80%": 0.84, "90%": 1.28, "95%": 1.64, "99%": 2.33}

FEATURE_LABELS: dict[str, str] = {
    "store_nbr": "Store identity",
    "family": "Product family",
    "onpromotion": "Items on promotion today",
    "any_holiday": "Holiday / event day",
    "dow": "Day of week",
    "month": "Calendar month",
    "dom": "Day of month",
    "sales_lag_16": "Sales 16 days ago",
    "sales_lag_17": "Sales 17 days ago",
    "sales_lag_21": "Same weekday 3 weeks ago",
    "sales_lag_28": "Same weekday 4 weeks ago",
    "sales_lag_35": "Same weekday 5 weeks ago",
    "sales_roll_mean_7": "7-day rolling avg (lagged 16d)",
    "sales_roll_mean_28": "28-day rolling avg (lagged 16d)",
    "sales_roll_std_7": "7-day volatility (lagged 16d)",
    "promo_lag_1": "Items on promo yesterday",
    "promo_lead_1": "Items on promo tomorrow",
    "promo_roll_7": "7-day promo intensity",
    "is_weekend": "Weekend indicator",
    "is_payday_15": "Mid-month payday (15th)",
    "is_month_end": "Month-end payday",
    "is_payday": "Ecuador payday (15th/month-end)",
}

SYSTEM_PROMPT = """You are StockWise AI, an interactive grocery demand-forecasting assistant built on a Time-Series LightGBM model.
Rules:
1. NEVER invent or estimate numbers. ALWAYS call one of the provided Python tools first.
2. Lead with easy-to-explain metrics: Forecast Accuracy (1 - WAPE), Direct Fill Rate, Avg Daily Miss (MAE),
   Within +-15% Hit Rate, Shortage/Surplus Units Saved, Head-to-Head Win Rate, and R^2.
3. For "why" questions, call `explain_prediction` to get exact TreeSHAP drivers and explain them in plain English.
4. For "what if" questions, call `simulate_what_if` so the real trained LightGBM model computes the scenario.
5. Respect the user's current dashboard scope (store, family, restock sliders) unless they ask about another scope.
"""


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class AgentReply:
    answer: str
    traces: list[ToolTrace] = field(default_factory=list)
    explain_focus: dict[str, Any] | None = None


class StockwiseAgent:
    """Single clean class powering both the Streamlit dashboard and the conversational AI Agent."""

    def __init__(self) -> None:
        self.val_df = pd.read_parquet(ARTIFACTS_DIR / "val_predictions_shap.parquet")
        self.val_df["date"] = self.val_df["date"].astype(str).str.slice(0, 10)
        self.bundle = joblib.load(ARTIFACTS_DIR / "model.joblib")
        self.summary = json.loads((ARTIFACTS_DIR / "metrics_summary.json").read_text(encoding="utf-8"))
        self.eda = json.loads((ARTIFACTS_DIR / "eda.json").read_text(encoding="utf-8"))

        self.stores = sorted(int(s) for s in self.val_df["store_nbr"].unique())
        self.families = sorted(str(f) for f in self.val_df["family"].unique())
        self.dates = sorted(str(d) for d in self.val_df["date"].unique())

    # ------------------------------------------------------------------
    # Core Deterministic Analytics (used by Dashboard AND AI Agent)
    # ------------------------------------------------------------------
    def store_label(self, store_nbr: int) -> str:
        sub = self.val_df[self.val_df["store_nbr"] == int(store_nbr)]
        if len(sub):
            r = sub.iloc[0]
            return f"Store {store_nbr} ({r['city']}, Type {r['store_type']})"
        return f"Store {store_nbr}"

    def _slice(self, store_nbr: int | None = None, family: str | None = None) -> pd.DataFrame:
        df = self.val_df
        if store_nbr is not None:
            df = df[df["store_nbr"] == int(store_nbr)]
        if family and family.upper() != "ALL":
            df = df[df["family"].str.upper() == family.upper()]
        return df

    def kpis(self, store_nbr: int | None = None, family: str | None = None) -> dict[str, Any]:
        sub = self._slice(store_nbr, family)
        if len(sub) == 0:
            return {"error": "No data matches that store/family filter."}
        m = evaluate_predictions(
            sub["sales"].to_numpy(),
            sub["pred"].to_numpy(),
            sub["baseline"].to_numpy(),
            sub["sales_lag_21"].to_numpy(),
        )
        m["scope"] = {
            "store_label": self.store_label(store_nbr) if store_nbr is not None else "All 53 stores",
            "family": family if (family and family.upper() != "ALL") else "All 14 families",
            "dates": f"{self.dates[0]} to {self.dates[-1]}",
        }
        return m

    def daily_series(self, store_nbr: int | None = None, family: str | None = None) -> pd.DataFrame:
        sub = self._slice(store_nbr, family)
        return (
            sub.groupby("date", as_index=False)
            .agg({"sales": "sum", "pred": "sum", "baseline": "sum"})
            .sort_values("date")
        )

    def family_scorecard(self, store_nbr: int | None = None) -> pd.DataFrame:
        sub = self._slice(store_nbr, None)
        rows = []
        for fam, g in sub.groupby("family"):
            m = evaluate_predictions(g["sales"].to_numpy(), g["pred"].to_numpy(), g["baseline"].to_numpy(), g["sales_lag_21"].to_numpy())
            m["family"] = str(fam)
            rows.append(m)
        return pd.DataFrame(rows).sort_values("forecast_accuracy_pct", ascending=False).reset_index(drop=True)

    def day_type_scorecard(self, store_nbr: int | None = None, family: str | None = None) -> pd.DataFrame:
        sub = self._slice(store_nbr, family)
        masks = [
            ("Normal Weekdays", (sub["any_holiday"] == 0) & (sub["is_weekend"] == 0) & (sub["is_payday"] == 0)),
            ("Weekends", sub["is_weekend"] == 1),
            ("Holidays / Events", sub["any_holiday"] == 1),
            ("Paydays", sub["is_payday"] == 1),
        ]
        rows = []
        for lbl, mask in masks:
            g = sub[mask]
            if len(g) == 0:
                continue
            m = evaluate_predictions(g["sales"].to_numpy(), g["pred"].to_numpy(), g["baseline"].to_numpy(), g["sales_lag_21"].to_numpy())
            m["segment"] = lbl
            rows.append(m)
        return pd.DataFrame(rows)

    def weekday_summary(self, store_nbr: int | None = None, family: str | None = None) -> pd.DataFrame:
        sub = self._slice(store_nbr, family)
        agg = sub.groupby("dow", as_index=False).agg({"sales": "sum", "pred": "sum"}).sort_values("dow")
        agg["weekday"] = agg["dow"].map(lambda i: WEEKDAY_NAMES[int(i)])
        return agg

    def restock_plan(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
        days_to_cover: int = 7,
        service_level: str = "90%",
        stock_on_hand_days: float = 2.0,
    ) -> pd.DataFrame:
        z = SERVICE_LEVELS.get(service_level, 1.28)
        n_days = max(1, min(16, int(days_to_cover)))
        cover = max(0.0, float(stock_on_hand_days))
        sub = self._slice(store_nbr, family)
        rows = []
        for fam, g in sub.groupby("family"):
            dd = g.groupby("date", as_index=False).agg({"sales": "sum", "pred": "sum"}).sort_values("date")
            first = dd.iloc[:n_days]
            demand = float(first["pred"].sum())
            err_sd = float(np.std((dd["sales"] - dd["pred"]).to_numpy(), ddof=1)) if len(dd) > 1 else 0.0
            safety = z * err_sd * math.sqrt(n_days)
            on_hand = cover * demand / max(1, len(first))
            order_qty = max(0, round(demand + safety - on_hand))
            rows.append(
                {
                    "family": str(fam),
                    "forecast_demand": round(demand),
                    "safety_stock": round(safety),
                    "stock_on_hand": round(on_hand),
                    "order_quantity": int(order_qty),
                    "status": "Low stock" if cover < n_days / 2.0 else "OK",
                }
            )
        return pd.DataFrame(rows).sort_values("order_quantity", ascending=False).reset_index(drop=True)

    def explain_prediction(self, store_nbr: int, family: str, date: str) -> dict[str, Any]:
        date_str = str(date)[:10]
        m = (
            (self.val_df["store_nbr"] == int(store_nbr))
            & (self.val_df["family"].str.upper() == family.upper())
            & (self.val_df["date"] == date_str)
        )
        hits = self.val_df[m]
        if len(hits) == 0:
            return {"error": f"No prediction for Store {store_nbr}, {family}, {date_str}."}
        row = hits.iloc[0]

        base_log = float(row["shap_base_value"])
        pred_log = float(row["pred_log_raw"])
        base_u = float(np.expm1(max(0.0, base_log)))
        pred_u = float(row["pred"])
        actual_u = float(row["sales"])
        base_rule_u = float(row["baseline"])

        tot_log = pred_log - base_log
        tot_u = pred_u - base_u
        drivers = []
        for f in TS_FEATURES:
            sv = float(row[f"shap_{f}"])
            val = row[f]
            val_clean: Any = round(float(val), 2) if isinstance(val, (float, np.floating)) else int(val) if isinstance(val, (int, np.integer)) else str(val)
            drivers.append(
                {
                    "feature": f,
                    "label": FEATURE_LABELS.get(f, f),
                    "value": val_clean,
                    "pct_lift": round((math.exp(sv) - 1.0) * 100.0, 2),
                    "unit_impact": round(tot_u * (sv / tot_log) if abs(tot_log) > 1e-9 else 0.0, 1),
                    "shap_log": round(sv, 5),
                }
            )
        drivers.sort(key=lambda d: abs(d["shap_log"]), reverse=True)

        return {
            "store_nbr": int(row["store_nbr"]),
            "city": str(row["city"]),
            "store_type": str(row["store_type"]),
            "family": str(row["family"]),
            "date": date_str,
            "weekday": WEEKDAY_NAMES[int(row["dow"])],
            "holiday_desc": str(row["holiday_desc"]) if pd.notna(row["holiday_desc"]) else "",
            "actual_sales": round(actual_u, 1),
            "model_forecast": round(pred_u, 1),
            "simple_baseline": round(base_rule_u, 1),
            "lgbm_v1_forecast": round(float(row["lgbm_v1_pred"]), 1),
            "ols_forecast": round(float(row["ols_pred"]), 1),
            "error_units": round(pred_u - actual_u, 1),
            "error_saved_vs_baseline": round(abs(base_rule_u - actual_u) - abs(pred_u - actual_u), 1),
            "base_units": round(base_u, 1),
            "drivers": drivers,
            "context": {
                "onpromotion": int(row["onpromotion"]),
                "any_holiday": int(row["any_holiday"]),
                "is_payday": int(row["is_payday"]),
                "sales_lag_16": round(float(row["sales_lag_16"]), 1),
                "sales_roll_mean_7": round(float(row["sales_roll_mean_7"]), 1),
            },
        }

    def simulate_what_if(
        self,
        store_nbr: int,
        family: str,
        date: str,
        onpromotion: float | None = None,
        any_holiday: int | None = None,
        is_payday: int | None = None,
        sales_lag_16: float | None = None,
        sales_roll_mean_7: float | None = None,
    ) -> dict[str, Any]:
        date_str = str(date)[:10]
        m = (
            (self.val_df["store_nbr"] == int(store_nbr))
            & (self.val_df["family"].str.upper() == family.upper())
            & (self.val_df["date"] == date_str)
        )
        hits = self.val_df[m]
        if len(hits) == 0:
            return {"error": f"No row found for Store {store_nbr}, {family}, {date_str}."}
        row = hits.iloc[0]

        base = {c: row[c] for c in TS_FEATURES}
        mod = dict(base)
        overrides = {
            "onpromotion": onpromotion,
            "any_holiday": any_holiday,
            "is_payday": is_payday,
            "sales_lag_16": sales_lag_16,
            "sales_roll_mean_7": sales_roll_mean_7,
        }
        changes = {}
        for k, v in overrides.items():
            if v is not None and abs(float(v) - float(base[k])) > 1e-9:
                mod[k] = float(v)
                changes[k] = {"old": round(float(base[k]), 1), "new": round(float(v), 1)}
        if "onpromotion" in changes:
            delta_p = float(mod["onpromotion"]) - float(base["onpromotion"])
            mod["promo_roll_7"] = max(0.0, float(base["promo_roll_7"]) + delta_p)
            changes["promo_roll_7"] = {"old": round(float(base["promo_roll_7"]), 1), "new": round(float(mod["promo_roll_7"]), 1)}

        X = pd.DataFrame([base, mod])[TS_FEATURES]
        X["store_nbr"] = pd.Categorical(X["store_nbr"].astype(int), categories=self.bundle["store_categories"])
        X["family"] = pd.Categorical(X["family"].astype(str), categories=self.bundle["family_categories"])
        for c in TS_FEATURES:
            if c not in ("store_nbr", "family"):
                X[c] = pd.to_numeric(X[c], errors="coerce")

        preds = np.expm1(np.maximum(0.0, self.bundle["model"].predict(X)))
        orig_u, new_u = float(preds[0]), float(preds[1])
        return {
            "store_nbr": int(store_nbr),
            "family": str(row["family"]),
            "date": date_str,
            "actual_sales": round(float(row["sales"]), 1),
            "original_forecast": round(orig_u, 1),
            "scenario_forecast": round(new_u, 1),
            "delta_units": round(new_u - orig_u, 1),
            "delta_pct": round((new_u - orig_u) / orig_u * 100.0, 2) if orig_u > 0 else 0.0,
            "changes": changes,
        }

    def notable_predictions(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
        mode: str = "biggest_wins",
        top_n: int = 6,
    ) -> list[dict[str, Any]]:
        df = self._slice(store_nbr, family).copy()
        df["err"] = df["pred"] - df["sales"]
        df["abs_err"] = df["err"].abs()
        df["saved"] = (df["baseline"] - df["sales"]).abs() - df["abs_err"]
        if mode == "biggest_wins":
            df = df.sort_values("saved", ascending=False)
        elif mode == "underforecasts":
            df = df.sort_values("err", ascending=True)
        elif mode == "overforecasts":
            df = df.sort_values("err", ascending=False)
        else:
            df = df.sort_values("abs_err", ascending=False)
        return [
            {
                "date": r["date"],
                "store_nbr": int(r["store_nbr"]),
                "family": str(r["family"]),
                "actual": round(float(r["sales"]), 1),
                "forecast": round(float(r["pred"]), 1),
                "baseline": round(float(r["baseline"]), 1),
                "error": round(float(r["err"]), 1),
                "saved_vs_baseline": round(float(r["saved"]), 1),
                "holiday": str(r["holiday_desc"]) if pd.notna(r["holiday_desc"]) else "",
            }
            for _, r in df.head(top_n).iterrows()
        ]

    def rank_stores(self, family: str | None = None, worst: bool = False, top_n: int = 8) -> list[dict[str, Any]]:
        sub = self._slice(None, family)
        rows = []
        for st, g in sub.groupby("store_nbr"):
            m = evaluate_predictions(g["sales"].to_numpy(), g["pred"].to_numpy(), g["baseline"].to_numpy())
            r0 = g.iloc[0]
            rows.append(
                {
                    "store_nbr": int(st),
                    "city": str(r0["city"]),
                    "store_type": str(r0["store_type"]),
                    "accuracy_pct": m["forecast_accuracy_pct"],
                    "fill_rate_pct": m["fill_rate_pct"],
                    "mae_units": m["mae_units"],
                    "within_15_pct": m["within_15_pct_rate"],
                    "win_rate_pct": m["win_rate_vs_baseline_pct"],
                    "bias_pct": m["bias_pct"],
                }
            )
        rows.sort(key=lambda r: r["accuracy_pct"], reverse=not worst)
        return rows[:top_n]

    # ------------------------------------------------------------------
    # Conversational AI Agent (Built-in Analyst, Gemini, OpenAI)
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        context: dict[str, Any] | None = None,
        provider: str = "local",
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> AgentReply:
        ctx = context or {}
        prov = (provider or "local").lower()
        if prov == "gemini":
            key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if key:
                return self._ask_gemini(question, ctx, key, model_name or "gemini-2.5-flash")
        elif prov == "openai":
            key = api_key or os.getenv("OPENAI_API_KEY")
            if key:
                return self._ask_openai(question, ctx, key, model_name or "gpt-4o-mini")
        return self._ask_local(question, ctx)

    def _tool_map(self) -> dict[str, Any]:
        return {
            "get_kpis": lambda store_nbr=None, family=None: self.kpis(store_nbr, family),
            "get_family_scorecard": lambda store_nbr=None: self.family_scorecard(store_nbr).to_dict(orient="records"),
            "get_day_type_scorecard": lambda store_nbr=None, family=None: self.day_type_scorecard(store_nbr, family).to_dict(orient="records"),
            "get_model_benchmarks": lambda: self.summary["benchmarks"],
            "rank_stores": lambda family=None, worst=False, top_n=8: self.rank_stores(family, worst, top_n),
            "find_notable_predictions": lambda store_nbr=None, family=None, mode="biggest_wins", top_n=6: self.notable_predictions(store_nbr, family, mode, top_n),
            "explain_prediction": lambda store_nbr, family, date: self.explain_prediction(store_nbr, family, date),
            "simulate_what_if": lambda store_nbr, family, date, onpromotion=None, any_holiday=None, is_payday=None: self.simulate_what_if(store_nbr, family, date, onpromotion=onpromotion, any_holiday=any_holiday, is_payday=is_payday),
            "compute_restock_plan": lambda store_nbr=None, family=None, days_to_cover=7, service_level="90%", stock_on_hand_days=2.0: self.restock_plan(store_nbr, family, days_to_cover, service_level, stock_on_hand_days).to_dict(orient="records"),
        }

    def _ask_gemini(self, question: str, ctx: dict[str, Any], api_key: str, model_name: str) -> AgentReply:
        from google import genai
        from google.genai import types

        traces: list[ToolTrace] = []
        focus: dict[str, Any] | None = None

        def wrap(name: str, fn):
            def inner(**kwargs):
                nonlocal focus
                res = fn(**kwargs)
                traces.append(ToolTrace(name, kwargs, res))
                if name == "explain_prediction" and isinstance(res, dict) and "error" not in res:
                    focus = {"store_nbr": res["store_nbr"], "family": res["family"], "date": res["date"]}
                return res
            inner.__name__ = name
            inner.__doc__ = fn.__doc__
            return inner

        def get_kpis(store_nbr: int | None = None, family: str | None = None) -> dict:
            """Get Forecast Accuracy, Direct Fill Rate, MAE, RMSE, MdAPE, Shortage/Surplus units, Hit Rate, Win Rate, MASE, R^2, and Bias."""
            return self.kpis(store_nbr, family)

        def get_family_scorecard(store_nbr: int | None = None) -> list:
            """Get accuracy, fill rate, MAE, and inventory risk across all 14 grocery families."""
            return self.family_scorecard(store_nbr).to_dict(orient="records")

        def get_day_type_scorecard(store_nbr: int | None = None, family: str | None = None) -> list:
            """Compare Normal Weekdays, Weekends, Holidays/Events, and Paydays."""
            return self.day_type_scorecard(store_nbr, family).to_dict(orient="records")

        def get_model_benchmarks() -> list:
            """Compare all 6 trained models across Accuracy, Fill Rate, MAE, RMSE, Hit Rate, MASE, R^2, Bias."""
            return self.summary["benchmarks"]

        def explain_prediction(store_nbr: int, family: str, date: str) -> dict:
            """Explain WHY the model predicted a specific value for store_nbr, family, and date (YYYY-MM-DD) using exact TreeSHAP."""
            return self.explain_prediction(store_nbr, family, date)

        def simulate_what_if(store_nbr: int, family: str, date: str, onpromotion: float | None = None, any_holiday: int | None = None, is_payday: int | None = None) -> dict:
            """Run a live counterfactual what-if simulation on the trained LightGBM model."""
            return self.simulate_what_if(store_nbr, family, date, onpromotion=onpromotion, any_holiday=any_holiday, is_payday=is_payday)

        def compute_restock_plan(store_nbr: int | None = None, family: str | None = None, days_to_cover: int = 7, service_level: str = "90%", stock_on_hand_days: float = 2.0) -> list:
            """Calculate manager order quantities, safety stock, stock on hand, and Low stock / OK status."""
            return self.restock_plan(store_nbr, family, days_to_cover, service_level, stock_on_hand_days).to_dict(orient="records")

        tools = [wrap(f.__name__, f) for f in [get_kpis, get_family_scorecard, get_day_type_scorecard, get_model_benchmarks, explain_prediction, simulate_what_if, compute_restock_plan]]
        prompt = f"Dashboard scope: {ctx}\n\nQuestion: {question}"
        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, tools=tools, temperature=0.2),
            )
            return AgentReply(answer=resp.text or "Analysis complete.", traces=traces, explain_focus=focus)
        except Exception as exc:
            fb = self._ask_local(question, ctx)
            fb.answer = f"> *Gemini call failed (`{exc}`), answered using Built-in Analyst instead.*\n\n" + fb.answer
            return fb

    def _ask_openai(self, question: str, ctx: dict[str, Any], api_key: str, model_name: str) -> AgentReply:
        from openai import OpenAI

        traces: list[ToolTrace] = []
        focus: dict[str, Any] | None = None
        tmap = self._tool_map()
        schemas = [
            {"type": "function", "function": {"name": "get_kpis", "description": "Get Forecast Accuracy, Direct Fill Rate, MAE, RMSE, MdAPE, Shortage/Surplus units, Hit Rate, Win Rate, MASE, R^2, Bias.", "parameters": {"type": "object", "properties": {"store_nbr": {"type": "integer"}, "family": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "get_family_scorecard", "description": "Compare all 14 grocery families.", "parameters": {"type": "object", "properties": {"store_nbr": {"type": "integer"}}}}},
            {"type": "function", "function": {"name": "get_day_type_scorecard", "description": "Compare Normal Weekdays, Weekends, Holidays, Paydays.", "parameters": {"type": "object", "properties": {"store_nbr": {"type": "integer"}, "family": {"type": "string"}}}}},
            {"type": "function", "function": {"name": "get_model_benchmarks", "description": "Compare all 6 models.", "parameters": {"type": "object", "properties": {}}}},
            {"type": "function", "function": {"name": "explain_prediction", "description": "Explain a specific prediction via exact TreeSHAP.", "parameters": {"type": "object", "properties": {"store_nbr": {"type": "integer"}, "family": {"type": "string"}, "date": {"type": "string"}}, "required": ["store_nbr", "family", "date"]}}},
            {"type": "function", "function": {"name": "simulate_what_if", "description": "Run live counterfactual what-if simulation.", "parameters": {"type": "object", "properties": {"store_nbr": {"type": "integer"}, "family": {"type": "string"}, "date": {"type": "string"}, "onpromotion": {"type": "number"}, "any_holiday": {"type": "integer"}, "is_payday": {"type": "integer"}}, "required": ["store_nbr", "family", "date"]}}},
            {"type": "function", "function": {"name": "compute_restock_plan", "description": "Compute order quantities & safety stock.", "parameters": {"type": "object", "properties": {"store_nbr": {"type": "integer"}, "family": {"type": "string"}, "days_to_cover": {"type": "integer"}, "service_level": {"type": "string"}, "stock_on_hand_days": {"type": "number"}}}}},
        ]
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT + f"\nDashboard scope: {ctx}"},
            {"role": "user", "content": question},
        ]
        try:
            client = OpenAI(api_key=api_key)
            for _ in range(4):
                comp = client.chat.completions.create(model=model_name, messages=msgs, tools=schemas, tool_choice="auto", temperature=0.2)
                msg = comp.choices[0].message
                if not msg.tool_calls:
                    return AgentReply(answer=msg.content or "", traces=traces, explain_focus=focus)
                msgs.append(msg.model_dump(exclude_none=True))
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments or "{}")
                    res = tmap[tc.function.name](**args)
                    traces.append(ToolTrace(tc.function.name, args, res))
                    if tc.function.name == "explain_prediction" and isinstance(res, dict) and "error" not in res:
                        focus = {"store_nbr": res["store_nbr"], "family": res["family"], "date": res["date"]}
                    msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(res, default=str)})
            return AgentReply(answer="Analysis complete.", traces=traces, explain_focus=focus)
        except Exception as exc:
            fb = self._ask_local(question, ctx)
            fb.answer = f"> *OpenAI call failed (`{exc}`), answered using Built-in Analyst instead.*\n\n" + fb.answer
            return fb

    def _ask_local(self, question: str, ctx: dict[str, Any]) -> AgentReply:
        """Zero-API-key deterministic analyst using the exact same audited Python tools."""
        q, ql = question.strip(), question.lower()
        traces: list[ToolTrace] = []
        tmap = self._tool_map()

        def call(name: str, **kwargs):
            res = tmap[name](**kwargs)
            traces.append(ToolTrace(name, kwargs, res))
            return res

        # Entity extraction
        m_st = re.search(r"\bstore\s*#?\s*(\d{1,2})\b", q, re.I)
        store_nbr = int(m_st.group(1)) if (m_st and int(m_st.group(1)) in self.stores) else (None if "all stores" in ql else ctx.get("store_nbr"))

        family = ctx.get("family")
        upper = q.upper()
        for f in sorted(GROCERY_FAMILIES, key=len, reverse=True):
            if f in upper:
                family = f
                break

        date = None
        m_iso = re.search(r"\b(2017-(?:07|08)-\d{2})\b", q)
        if m_iso and m_iso.group(1) in self.dates:
            date = m_iso.group(1)
        else:
            m_md = re.search(r"\b(jul(?:y)?|aug(?:ust)?)\s*(\d{1,2})\b", q, re.I)
            if m_md:
                cand = f"2017-{'07' if m_md.group(1).lower().startswith('jul') else '08'}-{int(m_md.group(2)):02d}"
                if cand in self.dates:
                    date = cand

        # 1. What-If simulation
        if any(k in ql for k in ["what if", "what-if", "simulate", "suppose"]):
            st, fam, dt = store_nbr or 1, family or "BEVERAGES", date or "2017-08-11"
            kw: dict[str, Any] = {"store_nbr": st, "family": fam, "date": dt}
            mp = re.search(r"(\d+)\s*(?:items?\s*on\s*)?promo", ql)
            if mp:
                kw["onpromotion"] = float(mp.group(1))
            if any(p in ql for p in ["not a holiday", "no holiday", "without holiday"]):
                kw["any_holiday"] = 0
            elif "holiday" in ql:
                kw["any_holiday"] = 1
            if "payday" in ql:
                kw["is_payday"] = 0 if "not a payday" in ql else 1
            if len(kw) == 3:
                kw["onpromotion"] = 20.0
            sim = call("simulate_what_if", **kw)
            ans = (
                f"### What-If Simulation — Store {sim['store_nbr']} · {sim['family']} ({sim['date']})\n\n"
                f"- **Original forecast:** `{sim['original_forecast']:,.1f}` units *(actual: `{sim['actual_sales']:,.1f}`)*\n"
                f"- **Scenario forecast:** **`{sim['scenario_forecast']:,.1f}` units**\n"
                f"- **Change:** **`{sim['delta_units']:+,.1f}` units (`{sim['delta_pct']:+.2f}%`)**\n"
                f"- **Applied edits:** `{sim['changes']}`"
            )
            return AgentReply(answer=ans, traces=traces)

        # 2. Day-type comparison
        if any(k in ql for k in ["day type", "holidays vs", "holiday vs", "weekends vs", "on holidays"]):
            segs = call("get_day_type_scorecard", store_nbr=store_nbr, family=family)
            lines = ["| Day Type | Accuracy | Direct Fill Rate | Avg Miss (MAE) | Within ±15% | Win Rate | Error Reduction |", "|---|---:|---:|---:|---:|---:|---:|"]
            for s in segs:
                lines.append(f"| **{s['segment']}** | **{s['forecast_accuracy_pct']:.1f}%** | {s['fill_rate_pct']:.1f}% | {s['mae_units']:,.1f} u | {s['within_15_pct_rate']:.1f}% | {s['win_rate_vs_baseline_pct']:.1f}% | {s['error_reduction_pct']:+.1f}% |")
            return AgentReply(answer="### Accuracy by Day Type\n\n" + "\n".join(lines), traces=traces)

        # 3. Explain specific prediction (TreeSHAP)
        if date or any(k in ql for k in ["explain", "why did", "driver", "shap", "drop", "spike"]):
            st, fam, dt = store_nbr or 1, family or "BEVERAGES", date or "2017-08-11"
            exp = call("explain_prediction", store_nbr=st, family=fam, date=dt)
            if "error" in exp:
                return AgentReply(answer=exp["error"], traces=traces)
            hol = f"> **Holiday / Event:** {exp['holiday_desc']}\n\n" if exp["holiday_desc"] else ""
            top_up = "\n".join(f"- **{d['label']}** (`{d['value']}`): **`{d['unit_impact']:+,.0f}` units** (`{d['pct_lift']:+.1f}%`)" for d in exp["drivers"] if d["unit_impact"] > 0)[:3]
            pos_list = [d for d in exp["drivers"] if d["unit_impact"] > 0][:3]
            neg_list = [d for d in exp["drivers"] if d["unit_impact"] < 0][:3]
            pos_md = "\n".join(f"- **{d['label']}** (`{d['value']}`): **`{d['unit_impact']:+,.0f}` u** (`{d['pct_lift']:+.1f}%`)" for d in pos_list)
            neg_md = "\n".join(f"- **{d['label']}** (`{d['value']}`): **`{d['unit_impact']:+,.0f}` u** (`{d['pct_lift']:+.1f}%`)" for d in neg_list)
            ans = (
                f"### Prediction Explanation — Store {exp['store_nbr']} ({exp['city']}) · {exp['family']} · {exp['date']} ({exp['weekday']})\n\n"
                f"{hol}"
                f"| Actual | **StockWise AI** | Simple 3-Week Rule | Error Saved vs. Rule |\n|---:|---:|---:|---:|\n"
                f"| {exp['actual_sales']:,.0f} | **{exp['model_forecast']:,.0f}** | {exp['simple_baseline']:,.0f} | **{exp['error_saved_vs_baseline']:+,.0f} u** |\n\n"
                f"**Top upward drivers:**\n{pos_md}\n\n**Top downward drivers:**\n{neg_md}"
            )
            return AgentReply(answer=ans, traces=traces, explain_focus={"store_nbr": st, "family": fam, "date": dt})

        # 4. Restock plan
        if any(k in ql for k in ["order", "restock", "reorder", "safety stock"]):
            md = re.search(r"(\d{1,2})\s*days?", ql)
            days = int(md.group(1)) if md else int(ctx.get("days_to_cover", 7))
            svc = next((lvl for lvl in SERVICE_LEVELS if lvl in ql), str(ctx.get("service_level", "90%")))
            cover = float(ctx.get("stock_on_hand_days", 2.0))
            rows = call("compute_restock_plan", store_nbr=store_nbr, family=family, days_to_cover=days, service_level=svc, stock_on_hand_days=cover)
            lines = ["| Family | Demand | Safety Stock | Stock on Hand | **Order Qty** | Status |", "|---|---:|---:|---:|---:|---|"]
            for r in rows[:14]:
                lines.append(f"| {r['family']} | {r['forecast_demand']:,} | {r['safety_stock']:,} | {r['stock_on_hand']:,} | **{r['order_quantity']:,}** | {r['status']} |")
            return AgentReply(answer=f"### Recommended Order Plan ({days} days · {svc} service level · {cover:g}d on hand)\n\n" + "\n".join(lines), traces=traces)

        # 5. Model benchmarks
        if any(k in ql for k in ["benchmark", "compare model", "all 6", "models"]):
            bench = call("get_model_benchmarks")
            lines = ["| Model | Accuracy | Fill Rate | Avg Miss (MAE) | Big-Miss (RMSE) | Within ±15% | Win Rate | R² |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for b in bench:
                lines.append(f"| {b['model']} | **{b['forecast_accuracy_pct']:.1f}%** | {b['fill_rate_pct']:.1f}% | {b['mae_units']:.1f} u | {b['rmse_units']:.1f} u | {b['within_15_pct_rate']:.1f}% | {b['win_rate_vs_baseline_pct']:.1f}% | {b['r2']:.3f} |")
            return AgentReply(answer="### 6-Model Benchmark Comparison\n\n" + "\n".join(lines), traces=traces)

        # 6. Family breakdown
        if any(k in ql for k in ["famil", "aisle", "categor"]):
            fams = call("get_family_scorecard", store_nbr=store_nbr)
            lines = ["| Family | Accuracy | Fill Rate | Avg Miss (MAE) | Within ±15% | Unmet Units | Excess Units | Bias |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
            for f in fams:
                lines.append(f"| {f['family']} | **{f['forecast_accuracy_pct']:.1f}%** | {f['fill_rate_pct']:.1f}% | {f['mae_units']:,.1f} | {f['within_15_pct_rate']:.1f}% | {f['unmet_demand_units']:,.0f} | {f['excess_units']:,.0f} | {f['bias_pct']:+.1f}% |")
            return AgentReply(answer="### Scorecard by Product Family\n\n" + "\n".join(lines), traces=traces)

        # 7. Store ranking
        if any(k in ql for k in ["store", "rank", "best", "worst"]):
            worst = any(k in ql for k in ["worst", "lowest", "hardest"])
            sts = call("rank_stores", family=family, worst=worst, top_n=8)
            lines = ["| Store | City | Type | Accuracy | Fill Rate | Avg Miss (MAE) | Within ±15% | Win Rate |", "|---|---|---|---:|---:|---:|---:|---:|"]
            for s in sts:
                lines.append(f"| Store {s['store_nbr']} | {s['city']} | {s['store_type']} | **{s['accuracy_pct']:.1f}%** | {s['fill_rate_pct']:.1f}% | {s['mae_units']:,.1f} u | {s['within_15_pct']:.1f}% | {s['win_rate_pct']:.1f}% |")
            return AgentReply(answer=f"### {'Lowest' if worst else 'Highest'}-Accuracy Stores\n\n" + "\n".join(lines), traces=traces)

        # 8. Default: Executive KPI & Inventory Risk Summary
        k = call("get_kpis", store_nbr=store_nbr, family=family)
        sc = k["scope"]
        ans = (
            f"### Forecast & Inventory Risk Summary — {sc['store_label']} · {sc['family']}\n\n"
            f"| Metric | **StockWise AI** | Simple 3-Week Rule | Impact |\n|---|---:|---:|---|\n"
            f"| **Forecast Accuracy** | **{k['forecast_accuracy_pct']:.1f}%** | {k['baseline_accuracy_pct']:.1f}% | **{k['error_reduction_pct']:.1f}% fewer errors** |\n"
            f"| **Direct Fill Rate** | **{k['fill_rate_pct']:.1f}%** | {k['baseline_fill_rate_pct']:.1f}% | **{k['fill_rate_gain_pp']:+.1f} pp** |\n"
            f"| **Avg Daily Miss (MAE)** | **{k['mae_units']:,.1f} u** | {k['baseline_mae_units']:,.1f} u | Smaller miss per aisle-day |\n"
            f"| **Within ±15% Hit Rate** | **{k['within_15_pct_rate']:.1f}%** | {k['baseline_within_15_pct_rate']:.1f}% | **{k['within_15_gain_pp']:+.1f} pp** |\n"
            f"| **Shortage Units (Stockout Risk)** | **{k['unmet_demand_units']:,.0f} u** | {k['baseline_unmet_demand_units']:,.0f} u | **{k['unmet_demand_saved_units']:,.0f} u saved (−{k['unmet_demand_reduction_pct']:.1f}%)** |\n"
            f"| **Surplus Units (Overstock Risk)** | **{k['excess_units']:,.0f} u** | {k['baseline_excess_units']:,.0f} u | **{k['excess_units_saved']:,.0f} u saved (−{k['excess_units_reduction_pct']:.1f}%)** |\n"
            f"| **Head-to-Head Win Rate / R²** | **{k['win_rate_vs_baseline_pct']:.1f}% / {k['r2']:.3f}** | — | Beats rule on {k['win_rate_vs_baseline_pct']:.1f}% of days |"
        )
        return AgentReply(answer=ans, traces=traces)

"""Interactive AI Agent for StockWise AI — deterministic tool execution + LLM reasoning.

Design rule: The LLM never invents or guesses numbers. Every quantitative claim comes
from deterministic Python tools backed by the trained InventoryPrediction.ipynb model.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

from src.analytics import StockwiseDataStore
from src.config import GROCERY_FAMILIES, SERVICE_LEVELS


@dataclass
class ToolTrace:
    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class AgentResponse:
    answer: str
    tool_traces: list[ToolTrace] = field(default_factory=list)
    provider: str = "local"
    model_used: str = "deterministic-analyst"
    suggested_followups: list[str] = field(default_factory=list)
    explain_focus: dict[str, Any] | None = None  # optional (store_nbr, family, date) for inline chart


SYSTEM_INSTRUCTION = """You are StockWise AI, an interactive demand-forecasting and inventory decision-support analyst built directly on the Time-Series LightGBM model from InventoryPrediction.ipynb.

Core rules:
1. NEVER invent, estimate, or mentally compute forecast numbers, WAPE, bias, TreeSHAP contributions, or reorder quantities. ALWAYS call one or more provided tools first.
2. Explain predictions in clear, plain English that a grocery operations manager or stakeholder can act on immediately. Connect model features (recent sales lags, rolling averages, promotions, Ecuador paydays on the 15th/month-end, national/regional/local holidays, store/family baselines) to business intuition.
3. When explaining a specific prediction, ALWAYS call `explain_prediction` to get exact LightGBM TreeSHAP attributions and explain both:
   - What drove the forecast up or down (top positive & negative features and their % lift / unit impact), and
   - Why the model differed from the simple 3-week weekday baseline (if relevant).
4. When a user asks a counterfactual ("what if we increase promotions to 20?", "what if it wasn't a holiday?"), ALWAYS call `simulate_what_if` so the real trained LightGBM model produces the scenario forecast.
5. Respect the user's current dashboard context (active store filter, product family filter, restock assumptions) when the user doesn't specify another store/family explicitly.
6. Be concise, structured (bullet points or compact tables when helpful), and transparent about limitations (e.g., 16-day backtest window 2017-07-31 to 2017-08-15, safety stock uses in-window error SD, EDA patterns are associations).
"""


class StockwiseAgent:
    """Tool-augmented AI agent supporting Gemini, OpenAI, and a no-API-key Local Analyst."""

    def __init__(self, store: StockwiseDataStore):
        self.store = store

    # ------------------------------------------------------------------
    # Tool implementations (deterministic math only)
    # ------------------------------------------------------------------
    def _tool_get_model_overview(self) -> dict[str, Any]:
        return self.store.get_model_overview()

    def _tool_get_performance_kpis(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
    ) -> dict[str, Any]:
        return self.store.compute_kpis(store_nbr=store_nbr, family=family)

    def _tool_get_family_breakdown(self, store_nbr: int | None = None) -> dict[str, Any]:
        df = self.store.family_error_breakdown(store_nbr=store_nbr)
        return {
            "store_scope": self.store.store_label(store_nbr) if store_nbr is not None else "All 53 stores",
            "families": df.to_dict(orient="records"),
        }

    def _tool_get_store_ranking(
        self,
        family: str | None = None,
        metric: str = "wape",
        ascending: bool = True,
        top_n: int = 8,
    ) -> dict[str, Any]:
        return {
            "family_scope": family or "All 14 families",
            "metric": metric,
            "order": "lowest first" if ascending else "highest first",
            "stores": self.store.store_ranking(family=family, metric=metric, ascending=ascending, top_n=top_n),
        }

    def _tool_find_notable_predictions(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
        mode: str = "largest_errors",
        top_n: int = 8,
    ) -> dict[str, Any]:
        return {
            "mode": mode,
            "store_nbr": store_nbr,
            "family": family or "All 14 families",
            "rows": self.store.find_notable_predictions(
                store_nbr=store_nbr, family=family, mode=mode, top_n=top_n
            ),
        }

    def _tool_explain_prediction(
        self,
        store_nbr: int,
        family: str,
        date: str,
    ) -> dict[str, Any]:
        return self.store.explain_prediction(store_nbr=int(store_nbr), family=str(family), date=str(date))

    def _tool_simulate_what_if(
        self,
        store_nbr: int,
        family: str,
        date: str,
        onpromotion: float | None = None,
        any_holiday: int | None = None,
        is_payday: int | None = None,
        promo_roll_7: float | None = None,
        sales_lag_16: float | None = None,
        sales_roll_mean_7: float | None = None,
    ) -> dict[str, Any]:
        overrides: dict[str, float | int] = {}
        if onpromotion is not None:
            overrides["onpromotion"] = float(onpromotion)
        if any_holiday is not None:
            overrides["any_holiday"] = int(any_holiday)
        if is_payday is not None:
            overrides["is_payday"] = int(is_payday)
        if promo_roll_7 is not None:
            overrides["promo_roll_7"] = float(promo_roll_7)
        if sales_lag_16 is not None:
            overrides["sales_lag_16"] = float(sales_lag_16)
        if sales_roll_mean_7 is not None:
            overrides["sales_roll_mean_7"] = float(sales_roll_mean_7)
        return self.store.simulate_what_if(
            store_nbr=int(store_nbr), family=str(family), date=str(date), overrides=overrides
        )

    def _tool_compute_restock_plan(
        self,
        store_nbr: int | None = None,
        family: str | None = None,
        days_to_cover: int = 7,
        service_level: str = "90%",
        stock_on_hand_days: float = 2.0,
    ) -> dict[str, Any]:
        df = self.store.compute_restock_table(
            store_nbr=store_nbr,
            days_to_cover=int(days_to_cover),
            service_level=str(service_level),
            stock_on_hand_days=float(stock_on_hand_days),
            family=family,
        )
        return {
            "store_scope": self.store.store_label(store_nbr) if store_nbr is not None else "All 53 stores",
            "assumptions": {
                "days_to_cover": int(days_to_cover),
                "service_level": str(service_level),
                "z_score": SERVICE_LEVELS.get(str(service_level), 1.28),
                "stock_on_hand_days": float(stock_on_hand_days),
            },
            "total_recommended_order_units": int(df["order_quantity"].sum()) if len(df) else 0,
            "rows": df.to_dict(orient="records"),
        }

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        dispatch = {
            "get_model_overview": self._tool_get_model_overview,
            "get_performance_kpis": self._tool_get_performance_kpis,
            "get_family_breakdown": self._tool_get_family_breakdown,
            "get_store_ranking": self._tool_get_store_ranking,
            "find_notable_predictions": self._tool_find_notable_predictions,
            "explain_prediction": self._tool_explain_prediction,
            "simulate_what_if": self._tool_simulate_what_if,
            "compute_restock_plan": self._tool_compute_restock_plan,
        }
        fn = dispatch.get(name)
        if fn is None:
            return {"error": f"Unknown tool: {name}"}
        clean_args = {k: v for k, v in (arguments or {}).items() if v is not None}
        try:
            return fn(**clean_args)
        except Exception as exc:
            return {"error": f"Tool {name} failed: {exc}"}

    # ------------------------------------------------------------------
    # Tool JSON Schemas (shared by OpenAI & documentation)
    # ------------------------------------------------------------------
    @staticmethod
    def openai_tool_schemas() -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_model_overview",
                    "description": "Get the Time-Series LightGBM model overview, 6-model benchmark comparison (RMSLE/WAPE/Bias), global feature importances (mean |SHAP| and split counts), and training-period EDA highlights.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_performance_kpis",
                    "description": "Compute exact forecast units, actual units, WAPE, baseline WAPE, error reduction %, bias, and RMSLE for a store, family, or overall.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "store_nbr": {"type": "integer", "description": "Store number (1-54, excluding 52). Omit for all stores."},
                            "family": {"type": "string", "description": "Product family name (e.g. BEVERAGES, GROCERY I, PRODUCE). Omit for all families."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_family_breakdown",
                    "description": "Compare accuracy (WAPE, baseline WAPE, improvement %, bias, RMSLE) across all 14 grocery families for one store or all stores.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "store_nbr": {"type": "integer", "description": "Optional store number; omit for all 53 stores."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_store_ranking",
                    "description": "Rank the 53 Favorita stores by WAPE, bias, volume, RMSLE, or error reduction vs simple baseline.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "family": {"type": "string", "description": "Optional product family filter."},
                            "metric": {"type": "string", "enum": ["wape", "bias", "volume", "improvement", "rmsle"]},
                            "ascending": {"type": "boolean", "description": "True for lowest first (e.g. lowest/best WAPE), False for highest first."},
                            "top_n": {"type": "integer", "description": "Number of stores to return (1-20)."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_notable_predictions",
                    "description": "Find standout store-family-date predictions: largest_errors, largest_pct_errors, biggest_wins_vs_baseline, biggest_losses_vs_baseline, underforecasts (stockout risk), or overforecasts (waste risk).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "store_nbr": {"type": "integer"},
                            "family": {"type": "string"},
                            "mode": {
                                "type": "string",
                                "enum": [
                                    "largest_errors",
                                    "largest_pct_errors",
                                    "biggest_wins_vs_baseline",
                                    "biggest_losses_vs_baseline",
                                    "underforecasts",
                                    "overforecasts",
                                ],
                            },
                            "top_n": {"type": "integer"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "explain_prediction",
                    "description": "Explain WHY the Time-Series LightGBM model made a specific prediction for one store, product family, and date (2017-07-31 to 2017-08-15) using exact TreeSHAP feature contributions, holiday context, and comparison to the simple baseline, LGBM v1, and OLS.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "store_nbr": {"type": "integer", "description": "Store number (e.g. 1, 3, 44)."},
                            "family": {"type": "string", "description": "Product family (e.g. BEVERAGES, GROCERY I, PRODUCE)."},
                            "date": {"type": "string", "description": "Validation date in YYYY-MM-DD format (2017-07-31 to 2017-08-15)."},
                        },
                        "required": ["store_nbr", "family", "date"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "simulate_what_if",
                    "description": "Run a live counterfactual what-if simulation using the trained LightGBM model by changing promotions, holiday status, payday status, or recent sales lags on a validation date.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "store_nbr": {"type": "integer"},
                            "family": {"type": "string"},
                            "date": {"type": "string", "description": "YYYY-MM-DD (2017-07-31 to 2017-08-15)"},
                            "onpromotion": {"type": "number", "description": "Hypothetical number of items on promotion that day."},
                            "any_holiday": {"type": "integer", "description": "Set to 1 for holiday/event day, 0 for non-holiday."},
                            "is_payday": {"type": "integer", "description": "Set to 1 for payday, 0 for non-payday."},
                            "promo_roll_7": {"type": "number", "description": "Optional explicit 7-day rolling promo count."},
                            "sales_lag_16": {"type": "number", "description": "Optional hypothetical sales 16 days ago."},
                            "sales_roll_mean_7": {"type": "number", "description": "Optional hypothetical 7-day rolling average sales."},
                        },
                        "required": ["store_nbr", "family", "date"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "compute_restock_plan",
                    "description": "Calculate recommended order quantities, forecast demand, safety stock, stock on hand, and Low stock / OK status using the exact dashboard formula.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "store_nbr": {"type": "integer"},
                            "family": {"type": "string"},
                            "days_to_cover": {"type": "integer", "description": "Planning horizon in days (1-16, default 7)."},
                            "service_level": {"type": "string", "enum": ["80%", "90%", "95%", "99%"]},
                            "stock_on_hand_days": {"type": "number", "description": "Assumed stock on hand in days of demand (0-7, default 2.0)."},
                        },
                    },
                },
            },
        ]

    # ------------------------------------------------------------------
    # Public chat entry point
    # ------------------------------------------------------------------
    def ask(
        self,
        question: str,
        context: dict[str, Any] | None = None,
        history: list[dict[str, str]] | None = None,
        provider: str = "local",
        api_key: str | None = None,
        model_name: str | None = None,
    ) -> AgentResponse:
        context = context or {}
        history = history or []
        provider_clean = (provider or "local").strip().lower()

        if provider_clean == "gemini":
            key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
            if key:
                return self._ask_gemini(
                    question=question,
                    context=context,
                    history=history,
                    api_key=key,
                    model_name=model_name or "gemini-2.5-flash",
                )
        elif provider_clean == "openai":
            key = api_key or os.getenv("OPENAI_API_KEY")
            if key:
                return self._ask_openai(
                    question=question,
                    context=context,
                    history=history,
                    api_key=key,
                    model_name=model_name or "gpt-4o-mini",
                )

        return self._ask_local(question=question, context=context)

    # ------------------------------------------------------------------
    # Gemini Backend (google-genai native function calling)
    # ------------------------------------------------------------------
    def _ask_gemini(
        self,
        question: str,
        context: dict[str, Any],
        history: list[dict[str, str]],
        api_key: str,
        model_name: str,
    ) -> AgentResponse:
        from google import genai
        from google.genai import types

        traces: list[ToolTrace] = []
        explain_focus: dict[str, Any] | None = None

        def _wrap(tool_name: str, fn):
            def wrapped(**kwargs):
                nonlocal explain_focus
                res = fn(**kwargs)
                traces.append(ToolTrace(name=tool_name, arguments=kwargs, result=res))
                if tool_name == "explain_prediction" and isinstance(res, dict) and "error" not in res:
                    explain_focus = {
                        "store_nbr": res["store_nbr"],
                        "family": res["family"],
                        "date": res["date"],
                    }
                return res

            wrapped.__name__ = tool_name
            wrapped.__doc__ = fn.__doc__
            return wrapped

        # Define cleanly typed functions for Gemini automatic tool calling
        def get_model_overview() -> dict:
            """Get the Time-Series LightGBM model overview, 6-model benchmark comparison, global feature importances, and EDA highlights."""
            return self._tool_get_model_overview()

        def get_performance_kpis(store_nbr: int | None = None, family: str | None = None) -> dict:
            """Compute exact forecast units, actual units, WAPE, baseline WAPE, error reduction %, bias, and RMSLE."""
            return self._tool_get_performance_kpis(store_nbr=store_nbr, family=family)

        def get_family_breakdown(store_nbr: int | None = None) -> dict:
            """Compare WAPE, baseline WAPE, improvement %, bias, and RMSLE across all 14 grocery families."""
            return self._tool_get_family_breakdown(store_nbr=store_nbr)

        def get_store_ranking(
            family: str | None = None,
            metric: str = "wape",
            ascending: bool = True,
            top_n: int = 8,
        ) -> dict:
            """Rank the 53 Favorita stores by metric (wape, bias, volume, improvement, rmsle)."""
            return self._tool_get_store_ranking(family=family, metric=metric, ascending=ascending, top_n=top_n)

        def find_notable_predictions(
            store_nbr: int | None = None,
            family: str | None = None,
            mode: str = "largest_errors",
            top_n: int = 8,
        ) -> dict:
            """Find standout predictions: largest_errors, largest_pct_errors, biggest_wins_vs_baseline, biggest_losses_vs_baseline, underforecasts, or overforecasts."""
            return self._tool_find_notable_predictions(store_nbr=store_nbr, family=family, mode=mode, top_n=top_n)

        def explain_prediction(store_nbr: int, family: str, date: str) -> dict:
            """Explain WHY the model made a specific prediction for store_nbr, family, and date (YYYY-MM-DD) using exact LightGBM TreeSHAP attributions."""
            return self._tool_explain_prediction(store_nbr=store_nbr, family=family, date=date)

        def simulate_what_if(
            store_nbr: int,
            family: str,
            date: str,
            onpromotion: float | None = None,
            any_holiday: int | None = None,
            is_payday: int | None = None,
            promo_roll_7: float | None = None,
            sales_lag_16: float | None = None,
            sales_roll_mean_7: float | None = None,
        ) -> dict:
            """Run a live counterfactual what-if prediction using the trained LightGBM model."""
            return self._tool_simulate_what_if(
                store_nbr=store_nbr,
                family=family,
                date=date,
                onpromotion=onpromotion,
                any_holiday=any_holiday,
                is_payday=is_payday,
                promo_roll_7=promo_roll_7,
                sales_lag_16=sales_lag_16,
                sales_roll_mean_7=sales_roll_mean_7,
            )

        def compute_restock_plan(
            store_nbr: int | None = None,
            family: str | None = None,
            days_to_cover: int = 7,
            service_level: str = "90%",
            stock_on_hand_days: float = 2.0,
        ) -> dict:
            """Calculate recommended order quantities, forecast demand, safety stock, stock on hand, and Low stock/OK status."""
            return self._tool_compute_restock_plan(
                store_nbr=store_nbr,
                family=family,
                days_to_cover=days_to_cover,
                service_level=service_level,
                stock_on_hand_days=stock_on_hand_days,
            )

        wrapped_tools = [
            _wrap("get_model_overview", get_model_overview),
            _wrap("get_performance_kpis", get_performance_kpis),
            _wrap("get_family_breakdown", get_family_breakdown),
            _wrap("get_store_ranking", get_store_ranking),
            _wrap("find_notable_predictions", find_notable_predictions),
            _wrap("explain_prediction", explain_prediction),
            _wrap("simulate_what_if", simulate_what_if),
            _wrap("compute_restock_plan", compute_restock_plan),
        ]

        # Build explicit prompt with dashboard context + short recent history
        ctx_line = (
            f"Current dashboard context: store_nbr={context.get('store_nbr')}, "
            f"family={context.get('family')}, days_to_cover={context.get('days_to_cover', 7)}, "
            f"service_level={context.get('service_level', '90%')}, "
            f"stock_on_hand_days={context.get('stock_on_hand_days', 2.0)}."
        )
        contents: list[Any] = []
        for msg in history[-6:]:
            role = "user" if msg.get("role") == "user" else "model"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg.get("content", ""))]))
        contents.append(types.Content(role="user", parts=[types.Part.from_text(text=f"{ctx_line}\n\nUser question: {question}")]))

        try:
            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    tools=wrapped_tools,
                    temperature=0.2,
                ),
            )
            answer_text = resp.text or "I ran the analysis tools, but did not receive a text summary."
            return AgentResponse(
                answer=answer_text,
                tool_traces=traces,
                provider="gemini",
                model_used=model_name,
                explain_focus=explain_focus,
            )
        except Exception as exc:
            fallback = self._ask_local(question=question, context=context)
            fallback.answer = (
                f"> *Gemini API call failed (`{exc}`), so I answered using the built-in deterministic analyst instead.*\n\n"
                + fallback.answer
            )
            return fallback

    # ------------------------------------------------------------------
    # OpenAI Backend (tool-calling loop)
    # ------------------------------------------------------------------
    def _ask_openai(
        self,
        question: str,
        context: dict[str, Any],
        history: list[dict[str, str]],
        api_key: str,
        model_name: str,
    ) -> AgentResponse:
        from openai import OpenAI

        traces: list[ToolTrace] = []
        explain_focus: dict[str, Any] | None = None

        ctx_line = (
            f"Current dashboard context: store_nbr={context.get('store_nbr')}, "
            f"family={context.get('family')}, days_to_cover={context.get('days_to_cover', 7)}, "
            f"service_level={context.get('service_level', '90%')}, "
            f"stock_on_hand_days={context.get('stock_on_hand_days', 2.0)}."
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_INSTRUCTION + "\n" + ctx_line}]
        for msg in history[-6:]:
            messages.append({"role": msg.get("role", "user"), "content": msg.get("content", "")})
        messages.append({"role": "user", "content": question})

        try:
            client = OpenAI(api_key=api_key)
            tools = self.openai_tool_schemas()
            for _ in range(5):
                completion = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=0.2,
                )
                msg = completion.choices[0].message
                if not msg.tool_calls:
                    return AgentResponse(
                        answer=msg.content or "",
                        tool_traces=traces,
                        provider="openai",
                        model_used=model_name,
                        explain_focus=explain_focus,
                    )

                messages.append(msg.model_dump(exclude_none=True))
                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments or "{}")
                    res = self.execute_tool(tc.function.name, args)
                    traces.append(ToolTrace(name=tc.function.name, arguments=args, result=res))
                    if tc.function.name == "explain_prediction" and isinstance(res, dict) and "error" not in res:
                        explain_focus = {
                            "store_nbr": res["store_nbr"],
                            "family": res["family"],
                            "date": res["date"],
                        }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": json.dumps(res, default=str),
                        }
                    )

            return AgentResponse(
                answer="Completed tool execution.",
                tool_traces=traces,
                provider="openai",
                model_used=model_name,
                explain_focus=explain_focus,
            )
        except Exception as exc:
            fallback = self._ask_local(question=question, context=context)
            fallback.answer = (
                f"> *OpenAI API call failed (`{exc}`), so I answered using the built-in deterministic analyst instead.*\n\n"
                + fallback.answer
            )
            return fallback

    # ------------------------------------------------------------------
    # Entity extraction helpers for Built-in Deterministic Analyst
    # ------------------------------------------------------------------
    def _extract_store(self, text: str, default_store: int | None) -> int | None:
        m = re.search(r"\bstore\s*#?\s*(\d{1,2})\b", text, re.IGNORECASE)
        if m:
            st = int(m.group(1))
            if st in self.store.stores:
                return st
        if re.search(r"\ball\s+stores\b", text, re.IGNORECASE):
            return None
        return default_store

    def _extract_two_stores(self, text: str) -> tuple[int, int] | None:
        matches = re.findall(r"\bstore\s*#?\s*(\d{1,2})\b", text, re.IGNORECASE)
        valid = [int(x) for x in matches if int(x) in self.store.stores]
        if len(valid) >= 2 and valid[0] != valid[1]:
            return valid[0], valid[1]
        m = re.search(r"\bstores?\s+(\d{1,2})\s*(?:vs\.?|and|versus|to)\s*(\d{1,2})\b", text, re.IGNORECASE)
        if m:
            a, b = int(m.group(1)), int(m.group(2))
            if a in self.store.stores and b in self.store.stores and a != b:
                return a, b
        return None

    def _extract_family(self, text: str, default_family: str | None) -> str | None:
        upper = text.upper()
        # Sort longest first so "GROCERY II" matches before "GROCERY I"
        for fam in sorted(GROCERY_FAMILIES, key=len, reverse=True):
            if fam in upper:
                return fam
        # Friendly aliases
        aliases = {
            "BREAD": "BREAD/BAKERY",
            "BAKERY": "BREAD/BAKERY",
            "FROZEN": "FROZEN FOODS",
            "PREPARED": "PREPARED FOODS",
            "PERSONAL": "PERSONAL CARE",
            "MEAT": "MEATS",
            "BEVERAGE": "BEVERAGES",
            "DRINKS": "BEVERAGES",
        }
        for alias, fam in aliases.items():
            if re.search(rf"\b{alias}\b", upper):
                return fam
        if re.search(r"\ball\s+families\b", text, re.IGNORECASE):
            return None
        return default_family

    def _extract_date(self, text: str) -> str | None:
        # Full ISO date
        m = re.search(r"\b(2017-(?:07|08)-\d{2})\b", text)
        if m and m.group(1) in self.store.dates:
            return m.group(1)
        # Month + day like "Aug 11", "August 6", "Jul 31", "July 31"
        m2 = re.search(r"\b(jul(?:y)?|aug(?:ust)?)\s*(\d{1,2})(?:st|nd|rd|th)?\b", text, re.IGNORECASE)
        if m2:
            mon = "07" if m2.group(1).lower().startswith("jul") else "08"
            day = int(m2.group(2))
            cand = f"2017-{mon}-{day:02d}"
            if cand in self.store.dates:
                return cand
        # Day-first like "11 Aug"
        m3 = re.search(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(jul(?:y)?|aug(?:ust)?)\b", text, re.IGNORECASE)
        if m3:
            mon = "07" if m3.group(2).lower().startswith("jul") else "08"
            day = int(m3.group(1))
            cand = f"2017-{mon}-{day:02d}"
            if cand in self.store.dates:
                return cand
        return None

    # ------------------------------------------------------------------
    # Built-in Deterministic Local Analyst (Zero API Key Required)
    # ------------------------------------------------------------------
    def _ask_local(self, question: str, context: dict[str, Any]) -> AgentResponse:
        q = question.strip()
        ql = q.lower()
        traces: list[ToolTrace] = []
        explain_focus: dict[str, Any] | None = None

        def call(tool_name: str, **kwargs):
            res = self.execute_tool(tool_name, kwargs)
            traces.append(ToolTrace(name=tool_name, arguments=kwargs, result=res))
            return res

        default_store = context.get("store_nbr")
        default_family = context.get("family")
        days_default = int(context.get("days_to_cover", 7))
        svc_default = str(context.get("service_level", "90%"))
        cover_default = float(context.get("stock_on_hand_days", 2.0))

        store_nbr = self._extract_store(q, default_store)
        family = self._extract_family(q, default_family)
        date = self._extract_date(q)

        # 1. What-If Counterfactual Simulation
        if any(k in ql for k in ["what if", "what-if", "simulate", "counterfactual", "hypothetical", "suppose", "if we increase", "if we set"]):
            st = store_nbr if store_nbr is not None else 1
            fam = family or "BEVERAGES"
            dt = date or "2017-08-11"
            overrides: dict[str, Any] = {}

            m_promo = re.search(r"(\d+(?:\.\d+)?)\s*(?:items?\s*on\s*)?promo", ql) or re.search(r"promo(?:tion)?s?\s*(?:to|=|of)\s*(\d+(?:\.\d+)?)", ql)
            if m_promo:
                overrides["onpromotion"] = float(m_promo.group(1))
            elif "no promo" in ql or "zero promo" in ql:
                overrides["onpromotion"] = 0.0

            if any(p in ql for p in ["not a holiday", "no holiday", "without holiday", "holiday=0", "holiday to 0"]):
                overrides["any_holiday"] = 0
            elif any(p in ql for p in ["is a holiday", "holiday=1", "holiday to 1", "were a holiday", "was a holiday", "add a holiday"]):
                overrides["any_holiday"] = 1

            if any(p in ql for p in ["not a payday", "no payday", "payday=0"]):
                overrides["is_payday"] = 0
            elif any(p in ql for p in ["is a payday", "were a payday", "payday=1", "on payday"]):
                overrides["is_payday"] = 1

            if not overrides:
                overrides["onpromotion"] = 15.0

            sim = call("simulate_what_if", store_nbr=st, family=fam, date=dt, **overrides)
            if "error" in sim:
                return AgentResponse(answer=sim["error"], tool_traces=traces)

            changes_md = "\n".join(
                f"- **`{k}`**: `{v['old']}` → **`{v['new']}`**" + (f" *({v['note']})*" if "note" in v else "")
                for k, v in sim["applied_changes"].items()
            )
            shifts_md = "\n".join(
                f"- **{s['label']}** (`{s['feature']}`): `{s['pct_effect']:+.2f}%` shift in forecast"
                for s in sim["top_shap_shifts"][:5]
            )
            direction = "increases" if sim["delta_units"] >= 0 else "decreases"
            answer = (
                f"### What-If Simulation — Store {sim['store_nbr']} · {sim['family']} ({sim['date']})\n\n"
                f"Running the trained **Time-Series LightGBM** model with your scenario:\n"
                f"- **Original forecast:** `{sim['original_forecast']:,.1f}` units *(actual was `{sim['actual_sales']:,.1f}`)*\n"
                f"- **Scenario forecast:** **`{sim['scenario_forecast']:,.1f}` units**\n"
                f"- **Net impact:** Forecast **{direction}** by **`{sim['delta_units']:+,.1f}` units (`{sim['delta_pct']:+.2f}%`)**\n\n"
                f"**Applied feature changes:**\n{changes_md or '- *(No feature value changed from baseline)*'}\n\n"
                f"**Largest TreeSHAP shifts:**\n{shifts_md or '- Minimal shift in feature attributions.'}"
            )
            return AgentResponse(
                answer=answer,
                tool_traces=traces,
                suggested_followups=[
                    f"Explain Store {st} {fam} on {dt}",
                    f"What if Store {st} {fam} on {dt} has 0 items on promotion?",
                ],
            )

        # 2. Compare two stores
        pair = self._extract_two_stores(q)
        if pair is not None:
            st_a, st_b = pair
            ka = call("get_performance_kpis", store_nbr=st_a, family=family)
            kb = call("get_performance_kpis", store_nbr=st_b, family=family)
            answer = (
                f"### Store Comparison — Store {st_a} vs. Store {st_b} ({family or 'All 14 families'})\n\n"
                f"| Metric | {ka['scope']['store_label']} | {kb['scope']['store_label']} |\n"
                f"|---|---:|---:|\n"
                f"| Actual units | {ka['actual_units']:,.0f} | {kb['actual_units']:,.0f} |\n"
                f"| Forecast units | {ka['forecast_units']:,.0f} | {kb['forecast_units']:,.0f} |\n"
                f"| **Error (WAPE)** | **{ka['wape_pct']:.2f}%** | **{kb['wape_pct']:.2f}%** |\n"
                f"| Baseline WAPE | {ka['baseline_wape_pct']:.2f}% | {kb['baseline_wape_pct']:.2f}% |\n"
                f"| Error reduction vs baseline | {ka['wape_reduction_pct']:+.1f}% | {kb['wape_reduction_pct']:+.1f}% |\n"
                f"| **Bias** | **{ka['bias_pct']:+.2f}%** | **{kb['bias_pct']:+.2f}%** |\n"
                f"| RMSLE | {ka['rmsle']:.4f} | {kb['rmsle']:.4f} |\n"
            )
            better = st_a if ka["wape"] < kb["wape"] else st_b
            answer += f"\n**Takeaway:** **Store {better}** has the lower forecast error (WAPE) over the 16-day validation window."
            return AgentResponse(answer=answer, tool_traces=traces)

        # 3. Explain a specific prediction (explicit date OR "why" + store/family)
        if date is not None or any(k in ql for k in ["explain", "why did", "driver", "shap", "reason", "spike", "drop", "holiday"]):
            # If user asked about "biggest win" or "holiday" without specifying store/family/date, find the top notable one first
            if date is None and (store_nbr is None or family is None or "win" in ql or "beat" in ql or "worst" in ql or "error" in ql):
                mode = "biggest_wins_vs_baseline" if any(w in ql for w in ["win", "beat", "holiday", "baseline"]) else "largest_errors"
                notable = call("find_notable_predictions", store_nbr=store_nbr, family=family, mode=mode, top_n=5)
                rows = notable.get("rows", [])
                if rows:
                    top = rows[0]
                    st_t, fam_t, dt_t = top["store_nbr"], top["family"], top["date"]
                    exp = call("explain_prediction", store_nbr=st_t, family=fam_t, date=dt_t)
                    if "error" not in exp:
                        explain_focus = {"store_nbr": st_t, "family": fam_t, "date": dt_t}
                        return AgentResponse(
                            answer=self._format_explanation_markdown(exp, intro=f"Here is the #1 standout case (`{mode.replace('_', ' ')}`) for your scope:"),
                            tool_traces=traces,
                            explain_focus=explain_focus,
                            suggested_followups=[
                                f"What if Store {st_t} {fam_t} on {dt_t} was not a holiday?",
                                f"What if Store {st_t} {fam_t} on {dt_t} had 20 items on promotion?",
                            ],
                        )

            st_e = store_nbr if store_nbr is not None else 1
            fam_e = family or "BEVERAGES"
            dt_e = date or "2017-08-11"
            exp = call("explain_prediction", store_nbr=st_e, family=fam_e, date=dt_e)
            if "error" not in exp:
                explain_focus = {"store_nbr": st_e, "family": fam_e, "date": dt_e}
                return AgentResponse(
                    answer=self._format_explanation_markdown(exp),
                    tool_traces=traces,
                    explain_focus=explain_focus,
                    suggested_followups=[
                        f"What if Store {st_e} {fam_e} on {dt_e} had 20 items on promotion?",
                        f"What if Store {st_e} {fam_e} on {dt_e} was not a holiday?",
                        f"Show restock order recommendations for Store {st_e}",
                    ],
                )
            return AgentResponse(answer=exp["error"], tool_traces=traces)

        # 4. Restock / Reorder / Safety Stock
        if any(k in ql for k in ["order", "restock", "reorder", "safety stock", "stock on hand", "inventory", "how much should"]):
            m_days = re.search(r"(\d{1,2})\s*days?", ql)
            days = int(m_days.group(1)) if m_days else days_default
            days = max(1, min(16, days))
            svc = svc_default
            for lvl in SERVICE_LEVELS:
                if lvl in ql:
                    svc = lvl
                    break
            m_cov = re.search(r"(\d+(?:\.\d+)?)\s*days?\s*(?:of\s*)?(?:stock|cover|on\s*hand)", ql)
            cover = float(m_cov.group(1)) if m_cov else cover_default

            plan = call(
                "compute_restock_plan",
                store_nbr=store_nbr,
                family=family,
                days_to_cover=days,
                service_level=svc,
                stock_on_hand_days=cover,
            )
            rows = plan["rows"]
            table_lines = [
                "| Family | Forecast Demand | Safety Stock | Stock on Hand | **Order Qty** | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
            for r in rows[:14]:
                table_lines.append(
                    f"| {r['family']} | {r['forecast_demand']:,} | {r['safety_stock']:,} | "
                    f"{r['stock_on_hand']:,} | **{r['order_quantity']:,}** | {r['status']} |"
                )
            answer = (
                f"### Recommended Order Quantities — {plan['store_scope']}\n"
                f"*Assumptions: `{days}` days to cover · `{svc}` service level (`z={plan['assumptions']['z_score']}`) · `{cover}` days stock on hand*\n\n"
                f"**Total recommended order:** **`{plan['total_recommended_order_units']:,}` units**\n\n"
                + "\n".join(table_lines)
                + "\n\n*Formula: `order = max(0, round(forecast demand + z × daily_error_SD × √days − stock on hand))`.*"
            )
            return AgentResponse(answer=answer, tool_traces=traces)

        # 5. Model overview / benchmarks / feature importance
        if any(k in ql for k in ["how does", "model work", "benchmark", "compare model", "feature", "important", "ols", "architecture", "summary", "overview"]):
            ov = call("get_model_overview")
            bench_lines = [
                "| Model | RMSLE | WAPE | Bias |",
                "|---|---:|---:|---:|",
            ]
            for b in ov.get("benchmarks", []):
                bold = "**" if b["model"] == "LightGBM time-series" else ""
                bench_lines.append(
                    f"| {bold}{b['model']}{bold} | {bold}{b['rmsle']:.4f}{bold} | {bold}{b['wape']*100:.2f}%{bold} | {bold}{b['bias']*100:+.2f}%{bold} |"
                )
            shap_lines = [
                f"- **{f['label']}** (`{f['feature']}`): mean |SHAP| = `{f['mean_abs_shap_log']:.4f}` (~`{f['approx_avg_pct_effect']:.1f}%` typical multiplicative impact)"
                for f in ov.get("top_features_by_shap", [])[:7]
            ]
            answer = (
                f"### Model Overview — {ov['model_name']}\n\n"
                f"Trained on **{ov.get('train_rows', 545818):,} rows** (`2015-06-01` to `2017-07-30`, 53 Favorita stores excluding Store 52, 14 core grocery families) "
                f"and validated on the final 16 days (`{ov.get('val_window', '2017-07-31 to 2017-08-15')}`, **{ov.get('val_rows', 11872):,} rows**). "
                f"It predicts `log1p(sales)` using 22 leakage-free features (sales lags ≥ 16 days, 16-day-lagged rolling means/std, promo lags/leads/7-day sum, calendar, holiday, and Ecuador payday flags).\n\n"
                f"#### 6-Model Benchmark Comparison\n"
                + "\n".join(bench_lines)
                + "\n\n#### Top Global Prediction Drivers (by Exact Mean |TreeSHAP|)\n"
                + ("\n".join(shap_lines) if shap_lines else "- Run training to view TreeSHAP importances.")
            )
            return AgentResponse(
                answer=answer,
                tool_traces=traces,
                suggested_followups=[
                    "Which families have the highest forecast error?",
                    "Show the biggest wins over the simple baseline",
                    "Explain Store 1 BEVERAGES on 2017-08-11",
                ],
            )

        # 6. Store rankings (best/worst stores)
        if any(k in ql for k in ["which store", "best store", "worst store", "top store", "rank store", "stores have"]):
            worst = any(k in ql for k in ["worst", "highest error", "most error", "hardest", "bad"])
            metric = "improvement" if "baseline" in ql or "improve" in ql else "volume" if "volume" in ql or "biggest" in ql or "largest" in ql else "wape"
            ascending = (metric == "wape" and not worst)
            res = call("get_store_ranking", family=family, metric=metric, ascending=ascending, top_n=8)
            lines = [
                "| Store | City | Type | WAPE | Baseline WAPE | Improvement | Bias | Actual Units |",
                "|---|---|---|---:|---:|---:|---:|---:|",
            ]
            for s in res["stores"]:
                lines.append(
                    f"| Store {s['store_nbr']} | {s.get('city', '—')} | {s.get('store_type', '—')} | "
                    f"**{s['wape_pct']:.2f}%** | {s['baseline_wape_pct']:.2f}% | {s['wape_reduction_pct']:+.1f}% | "
                    f"{s['bias_pct']:+.2f}% | {s['actual_units']:,.0f} |"
                )
            title_adj = "Highest-Error" if worst else "Best-Performing" if metric == "wape" else f"Top Stores by {metric.title()}"
            answer = f"### {title_adj} Stores ({res['family_scope']})\n\n" + "\n".join(lines)
            return AgentResponse(answer=answer, tool_traces=traces)

        # 7. Family error breakdown
        if any(k in ql for k in ["famil", "categor", "which product", "hardest to predict", "easiest to predict"]):
            fb = call("get_family_breakdown", store_nbr=store_nbr)
            fams = fb["families"]
            easiest = fams[:3]
            hardest = list(reversed(fams[-3:]))
            lines = [
                "| Product Family | Model WAPE | Baseline WAPE | Error Reduction | Bias | Actual Units |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            for f in fams:
                lines.append(
                    f"| {f['family']} | **{f['wape_pct']:.2f}%** | {f['baseline_wape_pct']:.2f}% | "
                    f"{f['wape_reduction_pct']:+.1f}% | {f['bias_pct']:+.2f}% | {f['actual_units']:,.0f} |"
                )
            answer = (
                f"### Forecast Accuracy by Product Family — {fb['store_scope']}\n\n"
                f"- **Most accurate (lowest WAPE):** "
                + ", ".join(f"**{x['family']}** (`{x['wape_pct']:.1f}%`)" for x in easiest)
                + "\n- **Hardest to forecast (highest WAPE):** "
                + ", ".join(f"**{x['family']}** (`{x['wape_pct']:.1f}%`)" for x in hardest)
                + "\n\n"
                + "\n".join(lines)
            )
            return AgentResponse(answer=answer, tool_traces=traces)

        # 8. Notable errors / stockout risks / overforecasting / wins vs baseline
        if any(k in ql for k in ["error", "miss", "wrong", "stockout", "underforecast", "overforecast", "waste", "win", "beat", "worst", "anomal"]):
            if any(k in ql for k in ["win", "beat"]):
                mode = "biggest_wins_vs_baseline"
            elif any(k in ql for k in ["stockout", "under"]):
                mode = "underforecasts"
            elif any(k in ql for k in ["waste", "over"]):
                mode = "overforecasts"
            else:
                mode = "largest_errors"

            notable = call("find_notable_predictions", store_nbr=store_nbr, family=family, mode=mode, top_n=8)
            rows = notable["rows"]
            lines = [
                "| Date | Store | Family | Actual | Forecast | Baseline | Error | Holiday / Context |",
                "|---|---|---|---:|---:|---:|---:|---|",
            ]
            for r in rows:
                ctx = r.get("holiday_desc") or (f"{r.get('onpromotion', 0)} promos" if "onpromotion" in r else "")
                lines.append(
                    f"| {r['date']} | Store {r['store_nbr']} | {r['family']} | {r['actual_sales']:,.0f} | "
                    f"**{r['model_forecast']:,.0f}** | {r['simple_baseline']:,.0f} | {r['error_units']:+,.0f} | {ctx} |"
                )
            top = rows[0] if rows else None
            answer = f"### Standout Predictions — `{mode.replace('_', ' ')}`\n\n" + "\n".join(lines)
            followups = []
            if top:
                followups.append(f"Explain Store {top['store_nbr']} {top['family']} on {top['date']}")
            return AgentResponse(answer=answer, tool_traces=traces, suggested_followups=followups)

        # 9. Default: KPI summary + family snapshot for current scope
        kpis = call("get_performance_kpis", store_nbr=store_nbr, family=family)
        if "error" in kpis:
            return AgentResponse(answer=kpis["error"], tool_traces=traces)
        scope = kpis["scope"]
        answer = (
            f"### Forecast Performance — {scope['store_label']} · {scope['family']}\n"
            f"*Window: `{scope['date_start']}` to `{scope['date_end']}` ({scope['n_days']} days, {scope['n_rows']:,} series-days)*\n\n"
            f"- **Forecast units:** `{kpis['forecast_units']:,.0f}` vs. **Actual:** `{kpis['actual_units']:,.0f}` (`{kpis['unit_diff']:+,.0f}` units)\n"
            f"- **Error (WAPE):** **`{kpis['wape_pct']:.2f}%`** vs. Simple Baseline `{kpis['baseline_wape_pct']:.2f}%` (**`{kpis['wape_reduction_pct']:+.1f}%` error reduction**)\n"
            f"- **Bias:** **`{kpis['bias_pct']:+.2f}%`** — *{kpis['bias_interpretation']}*\n"
            f"- **RMSLE:** `{kpis['rmsle']:.4f}` (vs. Baseline `{kpis['baseline_rmsle']:.4f}`)\n\n"
            f"Ask me to **explain any specific date/store/family** with TreeSHAP (e.g., *\"Explain Store 1 BEVERAGES on 2017-08-11\"*), "
            f"**run a what-if simulation**, **rank stores/families**, or **compute a restock plan**."
        )
        return AgentResponse(
            answer=answer,
            tool_traces=traces,
            suggested_followups=[
                f"Explain Store {store_nbr or 1} {family or 'BEVERAGES'} on 2017-08-11",
                "Which families have the highest forecast error?",
                "What if Store 1 BEVERAGES on 2017-08-11 was not a holiday?",
            ],
        )

    @staticmethod
    def _format_explanation_markdown(exp: dict[str, Any], intro: str | None = None) -> str:
        header = (f"{intro}\n\n" if intro else "") + (
            f"### Prediction Explanation — Store {exp['store_nbr']} ({exp['city']}, Type {exp['store_type']}) "
            f"· {exp['family']} · {exp['date']} ({exp['weekday']})\n"
        )
        if exp.get("holiday_desc"):
            header += f"> **Holiday / Event:** {exp['holiday_desc']}\n"

        summary = (
            f"\n| Actual Sales | **Time-Series LGBM** | Simple Baseline (3-wk avg) | LGBM v1 (no lags) | OLS |\n"
            f"|---:|---:|---:|---:|---:|\n"
            f"| {exp['actual_sales']:,.1f} | **{exp['model_forecast']:,.1f}** | {exp['simple_baseline']:,.1f} | "
            f"{exp['lgbm_v1_forecast']:,.1f} | {exp['ols_forecast']:,.1f} |\n\n"
        )

        err_sign = "over-predicted" if exp["forecast_error_units"] > 0 else "under-predicted"
        beat_txt = (
            f"beat the simple baseline by **`{exp['error_saved_vs_baseline_units']:,.1f}` fewer units of error**"
            if exp["model_beat_baseline"]
            else f"trailed the simple baseline by `{abs(exp['error_saved_vs_baseline_units']):,.1f}` units"
        )
        narrative = (
            f"- **Accuracy:** The model {err_sign} actual demand by `{abs(exp['forecast_error_units']):,.1f}` units "
            f"(`{exp['forecast_error_pct']:+.1f}%`) and {beat_txt}.\n"
            f"- **How the model built `{exp['model_forecast']:,.1f}` units** (starting from global average log-base `{exp['shap_base_units']:,.1f}` units):\n"
        )

        pos = exp["top_positive_drivers"][:4]
        neg = exp["top_negative_drivers"][:4]

        pos_md = "\n".join(
            f"  - **{d['label']}** = `{d['value']}` → **`{d['pct_lift']:+.1f}%`** (`{d['approx_unit_impact']:+,.0f}` units)"
            for d in pos
        )
        neg_md = "\n".join(
            f"  - **{d['label']}** = `{d['value']}` → **`{d['pct_lift']:+.1f}%`** (`{d['approx_unit_impact']:+,.0f}` units)"
            for d in neg
        )

        grp_md = " · ".join(
            f"**{g['group']}**: `{g['pct_lift']:+.1f}%`" for g in exp["group_summary"]
        )
        return (
            header
            + summary
            + narrative
            + f"\n**Top upward drivers:**\n{pos_md or '  - None'}\n"
            + f"\n**Top downward drivers:**\n{neg_md or '  - None'}\n"
            + f"\n**Net effect by feature group:** {grp_md}"
        )

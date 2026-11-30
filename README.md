# StockWise AI — Grocery Demand Forecasting, Explainability & Decision-Support Agent

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20Time--Series-0B7A75)](https://lightgbm.readthedocs.io/)
[![Explainability](https://img.shields.io/badge/Explainability-Exact%20TreeSHAP-15803D)](#3-explain-predictions--live-what-if-simulator)

**StockWise AI** is an end-to-end grocery demand forecasting, inventory replenishment, and explainable AI decision-support system built on real Favorita supermarket sales data (**53 stores × 14 core grocery families**, `589,596` daily records from June 2015 through August 2017).

Instead of stopping at a black-box forecast, StockWise AI combines a **22-feature Time-Series LightGBM model** (**30.9% fewer forecast errors** than a traditional 3-week weekday baseline), an interactive **4-tab Streamlit dashboard**, exact **LightGBM TreeSHAP** per-prediction explanations, a **live counterfactual What-If simulator**, and a **tool-augmented AI Agent** that explains every prediction in plain English—strictly enforcing *"the LLM never does the math."*

---

## Executive Presentation

A non-technical, **12-slide executive PowerPoint** (15-minute pacing with presenter speaker notes and custom visuals) is included in this repository:

- **Slides:** [`presentation/StockWise_AI_Executive_Presentation.pptx`](presentation/StockWise_AI_Executive_Presentation.pptx)
- **Reproducible Generator Script:** [`presentation/build_deck.py`](presentation/build_deck.py)

---

## Key Results

Evaluated on an unseen **16-day holdout window** (`2017-07-31` to `2017-08-15`, `11,872` store-family-days) across all 53 stores (Store 52 excluded due to short 118-day history) and 14 core daily grocery families:

| Model | RMSLE ↓ | WAPE ↓ | Bias | vs. Simple 3-Week Baseline (WAPE) |
|---|---:|---:|---:|---:|
| **LightGBM Time-Series (22 features — Final)** | **0.2549** | **12.21%** | **+1.91%** | **−30.9% error reduction** |
| LightGBM v1 (no sales history, 14 features) | 0.3018 | 14.32% | −2.05% | −19.0% |
| Weekday average (last 3 same weekdays — Baseline) | 0.3205 | 17.68% | +1.50% | — |
| 28-day rolling average (flat) | 0.3410 | 20.54% | +2.71% | +16.2% |
| Seasonal naive (same weekday, 3 weeks ago) | 0.3717 | 19.09% | −1.91% | +8.0% |
| OLS Linear Regression | 0.4780 | 29.44% | −3.95% | +66.5% |

![Benchmark and 16-Day Backtest](presentation/assets/chart_benchmark_and_trend.png)

### Real-World Case Study: Holiday Awareness (Store 1 · Beverages · Aug 11, 2017)

On Friday, August 11, 2017 (Ecuador's *Primer Grito de Independencia* national holiday), downtown Quito Store 1 experienced a sharp holiday drop (`1,006` actual units). A traditional 3-week Friday rule blindly predicted `2,654` units; **StockWise AI** recognized both the national holiday and Store 1's location-specific holiday behavior, forecasting **`1,246` units**—preventing **~1,408 units of over-ordering error** in a single aisle on a single day.

<p align="center">
  <img src="presentation/assets/chart_holiday_case_study.png" alt="Holiday Case Study" width="49%" />
  <img src="presentation/assets/chart_explain_drivers.png" alt="Plain-English Forecast Drivers" width="49%" />
</p>

---

## Application Architecture & Features

### 1. Forecast Dashboard (`📈 Forecast`)
- **Interactive Controls:** Filter by any of the 53 stores (with city & store type metadata) and 14 grocery families; tune restock assumptions (**Days to cover** 1–16, **Service level** 80% / 90% / 95% / 99%, **Stock on hand** 0–7 days).
- **Executive KPI Strip:** Forecast units, Actual units, Error (WAPE vs. simple baseline), Bias, and % Error Reduction vs. simple baseline.
- **Interactive Plotly Visuals:** Daily Actual vs. Forecast vs. Simple Baseline trend, Error by Family (WAPE bars with amber baseline ticks), and Weekday Pattern comparison.
- **Recommended Order Quantities:** Transparent restock calculator (`order = max(0, round(demand + z × daily_error_SD × √days − stock_on_hand))`) with `Low stock` / `OK` status pills and 1-click CSV export.
- **Benchmark & Global Drivers Expander:** Full 6-model benchmark table alongside global mean `|TreeSHAP|` feature importances.

### 2. Exploratory Data Analysis (`🔍 Explore data`)
Training-period insights (`2015-06-01` to `2017-07-30`): daily volume + 28-day rolling average, weekday index (+30% weekend lift), monthly seasonality (+34% December peak), promotion buckets, holidays vs. paydays, sales by product family, and store-type benchmarks.

![Training Period Demand Drivers](presentation/assets/chart_eda_drivers.png)

### 3. Explain Predictions & Live What-If Simulator (`🧠 Explain predictions & What-If`)
- **Exact TreeSHAP (`pred_contrib=True`):** Breaks down any of the `11,872` validation predictions into base expectation + exact per-feature contributions (multiplicative `% lift`, approximate unit impact, and exact `log1p` SHAP), feature-group rollups, holiday event descriptions, and a 4-model side-by-side comparison.
- **Live What-If Counterfactual Simulator:** Modify `onpromotion`, `any_holiday`, `is_payday`, `sales_lag_16`, or `sales_roll_mean_7` and re-run the real trained LightGBM model live to inspect the exact forecast shift and TreeSHAP deltas.

### 4. Interactive AI Agent (`🤖 AI Agent`)
Designed around one strict rule: **the LLM never invents or estimates numbers.** Every quantitative response is backed by 8 deterministic Python tools with an expandable **Tool-Call Audit Trail** and inline TreeSHAP charts:

| Tool | Purpose |
|---|---|
| `explain_prediction` | Exact TreeSHAP attribution + holiday/store context + 4-model comparison for any store-family-date |
| `simulate_what_if` | Live counterfactual inference with the trained LightGBM model |
| `compute_restock_plan` | Exact order recommendations matching the dashboard restock controls |
| `get_performance_kpis` | Exact forecast units, actuals, WAPE, baseline WAPE, bias, and RMSLE |
| `get_family_breakdown` | Accuracy & baseline comparison across all 14 grocery families |
| `get_store_ranking` | Rank all 53 stores by WAPE, bias, volume, RMSLE, or baseline improvement |
| `find_notable_predictions` | Surface largest errors, biggest wins vs. baseline, stockout risks, or waste risks |
| `get_model_overview` | Architecture summary, 6-model benchmarks, global TreeSHAP importances, and EDA highlights |

Supports three engines selectable from the sidebar:
- **Built-in Deterministic Analyst (Zero API Key):** Works immediately out of the box with zero external API cost.
- **Google Gemini (`google-genai`):** Native function calling (`gemini-2.5-flash`, `gemini-2.5-pro`).
- **OpenAI (`openai`):** Native tool calling (`gpt-4o-mini`, `gpt-4o`).

---

## Project Structure

```text
stockwise-ai/
├── app.py                                 # 4-tab Streamlit dashboard & AI Agent UI
├── src/
│   ├── config.py                          # Feature schema, labels, paths & service levels
│   ├── train_model.py                     # Reproduces InventoryPrediction.ipynb + exports TreeSHAP
│   ├── analytics.py                       # Deterministic KPIs, restock math, TreeSHAP & what-if engine
│   ├── agent.py                           # Tool-augmented AI Agent (Local, Gemini, OpenAI)
│   └── charts.py                          # Plotly visualizations matching the dashboard palette
├── artifacts/
│   ├── ts_model.joblib                    # Pre-trained Time-Series LightGBM model (ready for What-If)
│   ├── val_features_and_shap.parquet      # 11,872 validation rows + exact 22-feature TreeSHAP values
│   └── model_metadata.json                # 6-model benchmarks + split & mean |SHAP| importances
├── data/
│   ├── forecasts.csv                      # 16-day validation forecasts vs. actuals & baseline
│   └── eda.json                           # Pre-computed training-period EDA aggregations
├── presentation/
│   ├── StockWise_AI_Executive_Presentation.pptx  # 12-slide non-technical executive deck (15 min)
│   ├── build_deck.py                      # Reproducible PowerPoint + chart generator
│   └── assets/                            # High-DPI executive charts
├── notebooks/
│   └── InventoryPrediction.ipynb          # Original modeling & evaluation notebook
├── tests/
│   └── test_analytics_and_agent.py        # Unit tests (KPIs, restock math, TreeSHAP, What-If, Agent)
├── .streamlit/config.toml                 # Custom dashboard theme
├── .env.example                           # Optional GEMINI_API_KEY / OPENAI_API_KEY template
└── requirements.txt                       # Python dependencies
```

---

## Quick Start

Pre-trained model artifacts (`artifacts/ts_model.joblib`, `artifacts/val_features_and_shap.parquet`) and processed data (`data/forecasts.csv`, `data/eda.json`) are already included in this repository—so you can launch the full app immediately without downloading the raw Kaggle dataset.

```bash
# 1. Clone the repository
git clone https://github.com/TajwarFahmid/StockWise-AI.git
cd StockWise-AI

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. (Optional) Configure Gemini or OpenAI API keys in .env
cp .env.example .env

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

### Run Automated Tests

```bash
pytest -v
```

### Retrain From Raw Kaggle Data (Optional)

If you want to retrain the models and regenerate all TreeSHAP artifacts from scratch, place the Kaggle [Store Sales — Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) CSVs (`train.csv`, `stores.csv`, `holidays_events.csv`, `oil.csv`) into `data/raw/` and run:

```bash
python -m src.train_model
```

### Rebuild the Executive PowerPoint (Optional)

```bash
python -m presentation.build_deck
```

---

## Limitations & Responsible Use

- **Category-level forecasts:** Predictions represent daily unit volume across 14 core grocery product families rather than individual SKUs.
- **Simulated inventory assumptions:** Stock on hand and delivery horizons are interactive planning assumptions until integrated with live POS/ERP inventory feeds.
- **Optimistic in-window safety stock:** Safety stock uses forecast error standard deviation from the 16-day validation window and should be calibrated on rolling out-of-sample residuals in production.
- **Decision support, not unattended autopilot:** Recommended order quantities are designed for store managers to inspect, challenge via the AI Agent, and approve.

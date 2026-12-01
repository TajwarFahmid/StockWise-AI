# StockWise AI — Grocery Demand Forecasting, Explainability & Decision-Support Agent

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20Time--Series-1B4332)](https://lightgbm.readthedocs.io/)
[![Explainability](https://img.shields.io/badge/Explainability-Exact%20TreeSHAP-2D6A4F)](#how-the-ai-agent-works)

**StockWise AI** is an end-to-end grocery demand forecasting, inventory replenishment, and explainable AI decision-support system built on real Favorita supermarket sales data (**53 stores × 14 core grocery categories**, `589,596` daily records from June 2015 through August 2017).

Instead of stopping at technical metrics like RMSLE and WAPE, StockWise AI evaluates every model on **easy-to-explain operational and business metrics**—including **Forecast Accuracy**, **Direct Fill Rate**, **Average Daily Unit Miss (MAE)**, **Shortage vs. Surplus Units Prevented**, **Within ±15% Hit Rate**, and **Head-to-Head Win Rate**—and pairs the model with an interactive **4-tab Streamlit dashboard**, exact **TreeSHAP** explanations, a **live What-If simulator**, and a **tool-augmented AI Agent**.

---

## Executive PowerPoint Presentation

A **12-slide executive PowerPoint** (Swiss Modernist Cobalt/Obsidian/White template with Franklin Gothic & Bahnschrift typography, 15-minute pacing with per-slide speaker notes and custom charts) is included in this repository:

- **Slides:** [`presentation/StockWise_AI_Executive_Presentation.pptx`](presentation/StockWise_AI_Executive_Presentation.pptx)
- **Reproducible Generator Script:** [`presentation/build_deck.py`](presentation/build_deck.py)

---

## Model Results — Easy-to-Explain Business & Accuracy Metrics

Evaluated on an unseen **16-day holdout window** (`2017-07-31` to `2017-08-15`, `11,872` store-aisle-days across all 53 stores and 14 everyday grocery categories):

| Model | Forecast Accuracy ↑ | Direct Fill Rate ↑ | Avg Daily Miss (MAE) ↓ | Big-Miss (RMSE) ↓ | Typical % Miss (MdAPE) ↓ | Within ±15% Hit Rate ↑ | MASE ↓ | R² ↑ | Bias | WAPE ↓ | RMSLE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **StockWise AI (Time-Series LightGBM)** | **87.8%** | **94.8%** | **127.9 u** | **315.6 u** | **11.6%** | **60.5%** | **0.640** | **0.967** | **+1.91%** | **12.21%** | **0.2549** |
| Basic AI (LightGBM v1, no sales history) | 85.7% | 91.8% | 150.0 u | 365.1 u | 14.0% | 52.8% | 0.750 | 0.956 | −2.05% | 14.32% | 0.3018 |
| Simple 3-Week Rule (same-weekday avg) | 82.3% | 91.9% | 185.2 u | 462.9 u | 15.6% | 48.5% | 0.926 | 0.929 | +1.51% | 17.68% | 0.3205 |
| Seasonal Naive (same weekday, 3 wks ago) | 80.9% | 89.5% | 199.9 u | 513.4 u | 17.0% | 45.3% | 1.000 | 0.913 | −1.91% | 19.09% | 0.3717 |
| Flat 28-Day Rolling Average | 79.5% | 91.1% | 215.1 u | 490.6 u | 18.9% | 41.6% | 1.076 | 0.921 | +2.71% | 20.54% | 0.3410 |
| OLS Linear Regression | 70.6% | 83.3% | 308.3 u | 707.0 u | 28.0% | 28.4% | 1.542 | 0.835 | −3.95% | 29.44% | 0.4780 |

### What These Metrics Mean in Plain English

- **Forecast Accuracy (`87.8%` vs. `82.3%` simple rule):** Volume-weighted share of total unit demand predicted accurately (`100% − WAPE`), cutting total error by **30.9%**.
- **Direct Fill Rate (`94.8%` vs. `91.9%`):** Share of customer unit demand met directly by the point forecast *before* adding a single unit of safety stock (`+2.9 pp`).
- **Avg Daily Miss / MAE (`127.9` vs. `185.2` units):** Average units missed per store-aisle-day (**31% smaller daily miss**).
- **Big-Miss Error / RMSE (`315.6` vs. `462.9` units):** Heavily penalizes large spike misses on holidays and weekends (**32% reduction**).
- **Typical % Miss / MdAPE (`11.6%`) & Within ±15% Hit Rate (`60.5%` vs. `48.5%`):** On a typical store-aisle-day, StockWise AI is within 11.6% of actual sales, landing within ±15% on **60.5%** of all aisle-days.
- **Shortage & Surplus Units Prevented:** Over 16 days across 53 stores, StockWise AI prevented **~366,000 shortage (stockout-risk) units (−36.4%)** and **~315,000 surplus (overstock/waste) units (−26.4%)** compared to the simple 3-week rule—over **681,000 fewer mis-ordered units** total.
- **Head-to-Head Win Rate (`61.0%+`), MASE (`0.640`), and $R^2$ (`0.967`):** Beats the simple 3-week rule on over 6 out of 10 store-aisle-days, beats seasonal naive by 36% (`MASE < 1.0`), and explains **96.7%** of daily sales variation.

![Accuracy, Fill Rate, Reliability & MAE](presentation/assets/chart_benchmark_and_trend.png)
![Inventory Risk Units Prevented & Accuracy by Day Type](presentation/assets/chart_inventory_impact.png)

### Real-World Case Study: Holiday Awareness (Store 1 · Beverages · Aug 11, 2017)

On Friday, August 11, 2017 (Ecuador's *Primer Grito de Independencia* national holiday), downtown Quito Store 1 experienced a sharp holiday drop (`1,006` actual units). A simple 3-week Friday rule blindly predicted `2,654` units; **StockWise AI** recognized both the national holiday and Store 1's location pattern, forecasting **`1,246` units**—preventing **~1,408 surplus units** in a single aisle on a single day.

<p align="center">
  <img src="presentation/assets/chart_holiday_case_study.png" alt="Holiday Case Study" width="49%" />
  <img src="presentation/assets/chart_explain_drivers.png" alt="Plain-English Forecast Drivers" width="49%" />
</p>

---

## How the AI Agent Works

StockWise AI's assistant is built on a strict **tool-calling architecture** governed by one non-negotiable rule: **the LLM never invents or guesses numbers.**

1. **Question + Dashboard Scope:** Every user prompt automatically receives the active dashboard filters (`store_nbr`, `family`, `days_to_cover`, `service_level`, `stock_on_hand_days`).
2. **Deterministic Tool Execution (9 Audited Python Tools):** The agent selects and executes one or more deterministic Python tools directly against the trained LightGBM model, exact TreeSHAP table, and metrics engine:
   - `get_performance_kpis` — Accuracy, Fill Rate, MAE, RMSE, MdAPE, Shortage/Surplus units, Hit Rate, Win Rate, MASE, $R^2$, Bias
   - `get_family_breakdown` — Full operational scorecard across all 14 grocery families
   - `get_day_type_performance` — Normal Weekdays vs. Weekends vs. Holidays/Events vs. Ecuador Paydays
   - `get_store_ranking` — Rank all 53 stores by accuracy, fill rate, MAE, hit rate, volume, or improvement
   - `find_notable_predictions` — Surface largest misses, biggest wins vs. simple rule, stockout risks, or overstock risks
   - `explain_prediction` — Exact LightGBM TreeSHAP (`pred_contrib=True`) breakdown + holiday name + 4-model comparison
   - `simulate_what_if` — Runs live counterfactual inference on the trained LightGBM model (promotions, holiday/payday flags, recent sales lags)
   - `compute_restock_plan` — Exact manager order table (`order = max(0, round(demand + safety − stock_on_hand))`)
   - `get_model_overview` — 6-model multi-metric benchmark, segment scorecards, global TreeSHAP importances, and metric glossary
3. **Plain-English Explanation + Audit Trail:** The agent translates tool results into clear business language, renders an inline **TreeSHAP driver chart** whenever explaining a specific day, and attaches an expandable **Tool-Call Audit Trail** showing the exact JSON inputs and outputs.
4. **Three Seamless Backends (Sidebar Switcher):**
   - **Built-in Deterministic Analyst (Default — Zero API Key):** Works immediately out of the box with zero external API cost.
   - **Google Gemini (`google-genai`):** Native function calling (`gemini-2.5-flash`, `gemini-2.5-pro`).
   - **OpenAI (`openai`):** Native tool calling (`gpt-4o-mini`, `gpt-4o`).

### Example Questions to Ask the AI Agent
- *"Show our fill rate, shortage units, excess units, and hit rate vs. simple rule"*
- *"Why did Store 1 BEVERAGES drop on 2017-08-11?"*
- *"How does accuracy compare on holidays vs. normal weekdays?"*
- *"What if Store 1 BEVERAGES on 2017-08-11 was not a holiday and had 20 items on promotion?"*
- *"Compare Store 1 vs. Store 3 across fill rate, MAE, and accuracy"*
- *"How much should we order for 10 days at 95% service level?"*

---

## How to Get & Run Our Dashboard

Pre-trained model artifacts (`artifacts/ts_model.joblib`, `artifacts/val_features_and_shap.parquet`, `artifacts/model_metadata.json`) and processed datasets (`data/forecasts.csv`, `data/eda.json`) are committed directly in this repository—so you can launch the full dashboard, TreeSHAP inspector, live What-If simulator, and AI Agent immediately without downloading the 116 MB raw Kaggle `train.csv`.

### Option A — Run Locally (3 Minutes)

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

# 4. (Optional) Add GEMINI_API_KEY or OPENAI_API_KEY in .env for LLM chat
cp .env.example .env

# 5. Launch the Streamlit dashboard
streamlit run app.py
```

Your browser will open at `http://localhost:8501` with all 4 interactive tabs:
1. **📈 Forecast & Metrics** — Executive KPI strips, Actual vs. Forecast chart, Family metric switcher, Inventory Risk prevented, Day-Type resilience, Recommended Order Quantities (+ CSV download), and 6-Model Benchmark + Metric Glossary.
2. **🔍 Explore data** — All 7 training-period exploratory visuals.
3. **🧠 Explain predictions & What-If** — Exact TreeSHAP feature breakdown + live LightGBM counterfactual simulator.
4. **🤖 AI Agent** — Conversational assistant with starter prompts, inline SHAP visuals, and tool-call audit trail.

### Option B — Deploy Free on Streamlit Community Cloud (Shareable Link)
1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** → select repository **`TajwarFahmid/StockWise-AI`**, branch **`main`**, main file **`app.py`**.
3. *(Optional)* Under **Advanced settings → Secrets**, add `GEMINI_API_KEY = "..."` or `OPENAI_API_KEY = "..."`.
4. Click **Deploy** — live in ~2 minutes with a public shareable URL.

### Tests, Retraining & Deck Regeneration

```bash
# Run unit tests (metrics, restock math, TreeSHAP reconciliation, What-If, AI Agent)
pytest -v

# Optional: Retrain all 6 models & rebuild TreeSHAP artifacts from raw Kaggle CSVs in data/raw/
python -m src.train_model

# Optional: Regenerate the 12-slide executive PowerPoint deck
python -m presentation.build_deck
```

---

## Project Structure

```text
StockWise-AI/
├── app.py                                 # 4-tab Streamlit dashboard & AI Agent UI
├── src/
│   ├── metrics.py                         # Comprehensive retail accuracy & inventory-risk metrics + glossary
│   ├── train_model.py                     # Reproduces InventoryPrediction.ipynb + multi-metric evaluation & TreeSHAP
│   ├── analytics.py                       # Deterministic KPIs, day-type/family scorecards, TreeSHAP & What-If engine
│   ├── agent.py                           # Tool-augmented AI Agent (9 deterministic tools; Local, Gemini, OpenAI)
│   ├── charts.py                          # Interactive Plotly charts
│   └── config.py                          # Feature schema, plain-English labels, paths & service levels
├── artifacts/
│   ├── ts_model.joblib                    # Pre-trained Time-Series LightGBM model
│   ├── val_features_and_shap.parquet      # 11,872 validation rows + exact 22-feature TreeSHAP attributions
│   └── model_metadata.json                # 6-model benchmarks, segment scorecards & global importances
├── data/
│   ├── forecasts.csv                      # 16-day validation forecasts vs. actuals & baseline
│   └── eda.json                           # Pre-computed training-period EDA aggregations
├── presentation/
│   ├── StockWise_AI_Executive_Presentation.pptx  # Redesigned 12-slide Warm Editorial PowerPoint (15 min)
│   ├── build_deck.py                      # Reproducible PowerPoint + high-DPI chart generator
│   └── assets/                            # High-DPI executive charts
├── notebooks/
│   └── InventoryPrediction.ipynb          # Original modeling & evaluation notebook
├── tests/
│   └── test_analytics_and_agent.py        # Automated test suite
├── .streamlit/config.toml                 # Custom dashboard theme
├── .env.example                           # Optional API key template
└── requirements.txt                       # Python dependencies
```

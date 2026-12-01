# Predicting Hourly Oslo City Bike Demand – with a GenAI Planning Agent

DATA3800 Introduction to Data Science with Scripting, OsloMet – final project
Group [NUMBER]: Salma Hassen Somo Ali, Hafsa Hassan Abdi

## Problem
Oslo City Bike stations run empty or full at rush hours, and operations staff need to know **when and where** demand will be high to move bikes in time.
We ask: *Can historical trip records predict the number of trips starting in a given hour, and can a GenAI agent turn these predictions into planning advice?*

## Pipeline

```
raw monthly CSVs -> clean trips -> hourly demand -> features -> models -> evaluation -> GenAI agent
```

| Notebook | Content |
|---|---|
| `notebooks/01_data_preparation.ipynb` | load, fix timestamps, cleaning rules, hourly table, anomaly flags, station profile |
| `notebooks/02_eda.ipynb` | duration, stations, weekdays, daily rhythm, season, autocorrelation, correlation heatmap |
| `notebooks/03_modeling.ipynb` | chronological split, 3 baselines, Random Forest / Gradient Boosting, time-series CV, comparison table, residuals, feature importance, confusion matrix |
| `notebooks/04_genai_agent.ipynb` | the agent: tools, sample dialogue, guardrails, limitations |

Shared code: `src/bike_pipeline.py` (data and features), `src/agent.py` (agent), `src/chat.py` (terminal chat for the live demo).
The Assignment 2 scripts are kept in `src/legacy/` for reference.

## How to reproduce

1. **Environment** (Python >= 3.9):
   ```bash
   python3 -m pip install -r requirements.txt
   ```
2. **Data.** Download the monthly trip files for September 2025 – September 2026 (CSV) from
   <https://oslobysykkel.no/apne-data/historisk> and put them in `data/raw/`.
3. **Run the notebooks in order** 01 → 02 → 03 → 04 (Restart & Run All).
4. **Agent with a language model** (optional, it also works offline):
   ```bash
   export LLM_PROVIDER=gemini
   export GEMINI_API_KEY=your-key        # free key: https://aistudio.google.com/apikey
   python3 src/chat.py
   ```

Outputs: `data/processed/` (tables), `models/agent_model.joblib`, `results/model_comparison.csv`, `results/summary.json`, `results/figures/`.

## Main results
Test period 1 Jul – 30 Sep 2026, average demand 232 trips per hour.

| Model | MAE | RMSE | R² |
|---|---|---|---|
| B1 Same hour last week (best baseline) | 60.8 | 98.5 | 0.720 |
| M1 Random Forest (calendar only) | 69.8 | 100.7 | 0.707 |
| M4 Random Forest (calendar + lags), best | 51.0 | 79.9 | 0.816 |

## Data notes
* Source: Oslo City Bike open data, NLOD 2.0.
* 1,266 timestamps without fractional seconds were wrongly reported as invalid in Assignment 2; fixed with `format="ISO8601"`.
* 13 extreme hours (e.g. 1,957 trips at 02:00) are flagged as anomalies; see notebook 01.
* Recorded trips measure used bikes, not unmet demand when stations are empty.
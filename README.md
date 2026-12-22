# 📈 Power Consumption Forecasting

> **Multi-model time-series forecasting for smart grid feeder-level energy consumption**
> Compares 6 models across 3 feeder types (Residential / Commercial / Industrial)

---

## 📋 Overview

This project builds a **daily energy consumption forecasting** pipeline for smart grid feeders. One script generates a year of synthetic feeder-level consumption, engineers calendar, lag and rolling features, and compares six forecasting models per feeder on a chronological train/test split. It also breaks each feeder's load into trend, weekly pattern and residual, and saves charts and metrics for every feeder.

Day-ahead feeder forecasts are what distribution utilities use for power purchase planning, load scheduling and spotting unusual demand.

---

## 🔌 The data

`generate_feeder_data()` simulates 365 days from 1 Jan 2024 for three feeders, giving **1,095 daily rows**:

| Feeder | Base load | Weekend effect | Growth over the year |
|---|---|---|---|
| `F-01_Residential` | ~0.85 MWh/day | +8% | +0.11 MWh/day |
| `F-02_Commercial` | ~2.4 MWh/day | −12% | +0.18 MWh/day |
| `F-03_Industrial` | ~8.5 MWh/day | −12% | +0.44 MWh/day |

Each day's value combines:
- a long-term upward trend
- a yearly seasonal cycle with a summer peak
- the weekday/weekend effect above
- random noise
- occasional outage-style dips (about 2% of days lose 25% of load)

Each row also carries `temp_c`, `humidity_pct` and an `is_holiday` flag. The data is saved to `data/feeder_daily_energy.csv`.

---

## ⚙️ Feature engineering

| Group | Features |
|---|---|
| Calendar | `day_of_week`, `month`, `day_of_year`, `week_of_year`, `is_weekend`, `quarter`, `is_holiday` |
| Cyclical encoding | `month_sin`, `month_cos`, `dow_sin`, `dow_cos` |
| Weather | `temp_c`, `humidity_pct` |
| Lags | `lag_1`, `lag_2`, `lag_7`, `lag_14`, `lag_28` (days) |
| Rolling statistics | `roll_mean_7`, `roll_mean_14`, `roll_mean_30`, `roll_std_7`, `roll_std_30`, calculated over the days *before* the forecast day |

---

## 🤖 Models compared

Each feeder is modelled separately. The first 80% of days are used for training and the last 20% for testing, in date order, so the models are always tested on days after the ones they learned from.

| # | Model | Notes |
|---|---|---|
| 1 | Baseline: same day last week | Uses `lag_7` as the forecast; the score every model must beat |
| 2 | Linear Regression | On standardised features |
| 3 | Ridge Regression | L2-regularised, `alpha=1.0` |
| 4 | Random Forest | 200 trees, max depth 10 |
| 5 | Gradient Boosting | scikit-learn, 200 trees, depth 5 |
| 6 | XGBoost | 300 trees, depth 6, learning rate 0.05 |

Every model is scored on **MAE, RMSE, R² and MAPE**, and the results are saved per feeder.

### 📊 Results

Test-period MAPE from a run of the current code (lower is better):

| Feeder | Baseline (last week) | Ridge Regression | XGBoost |
|---|---|---|---|
| Residential | 6.19% | **4.34%** | 6.91% |
| Commercial | 6.20% | **4.10%** | 5.11% |
| Industrial | 4.19% | **3.16%** | 3.58% |

Ridge regression beats the same-day-last-week baseline on every feeder. The tree models gain little on one year of smooth synthetic data, and XGBoost does worse than the baseline on the residential feeder. Full MAE, RMSE, R² and MAPE for all six models are written to `outputs/all_model_metrics.json`.

The pipeline also runs an additive **seasonal decomposition** (statsmodels, 7-day period) to separate each feeder's trend, weekly pattern and residual.

---

## 🛠️ Tech stack

`Python` · `pandas` · `NumPy` · `scikit-learn` · `XGBoost` · `statsmodels` · `Matplotlib` · `seaborn`

---

## 🚀 Getting started

**Requirements:** Python 3 with `pip`.

```bash
# 1. Clone the repo
git clone https://github.com/anshsingh0212/power-consumption-forecast.git
cd power-consumption-forecast

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the full pipeline: data generation, decomposition, models, charts
python src/forecast.py
```

Run the script from the repository root, because it uses relative paths. The data is seeded, so every run produces the same numbers.

### 🧪 Tests

```bash
pip install pytest
pytest
```

The tests check that no feature uses the energy of the day being forecast, and run the whole pipeline in a temporary folder.

**Configuration:** no environment variables are needed. Feeder parameters are in `generate_feeder_data()`, and the number of days is set in `main()`.

### 📊 Outputs

| File | Contents |
|---|---|
| `data/feeder_daily_energy.csv` | The generated daily feeder data |
| `outputs/decomposition_<feeder>.png` | Observed, trend, weekly and residual components |
| `outputs/forecast_<feeder>.png` | Actual vs XGBoost forecast on the test period, residuals, and MAE and MAPE for all six models |
| `outputs/model_comparison_<feeder>.csv` | MAE, RMSE, R² and MAPE per model |
| `outputs/all_feeders_overview.png` | Weekly-smoothed load for all feeders and monthly totals by feeder |
| `outputs/all_model_metrics.json` | Every model's metrics for every feeder |

`data/` and the files in `outputs/` are not committed. They are created when you run the script.

---

## 🏗️ Project structure

```
power-consumption-forecast/
├── src/
│   └── forecast.py      # data generation, features, models, decomposition, charts
├── tests/
│   └── test_forecast.py # leakage check and end-to-end run (pytest)
├── requirements.txt
└── README.md
```

---

## 🧭 Limitations and next steps

- **Weather is not linked to load.** Temperature and humidity are generated separately from consumption, so they add little signal here. With real data, weather is usually one of the strongest drivers.
- **SARIMA is imported but not yet used.** Adding it, or Prophet, would give a classical time-series model to compare against the machine-learning models.
- **One train/test split per feeder.** `TimeSeriesSplit` cross-validation would give more reliable scores.

Planned: add a SARIMA baseline, link weather to load in the generator, and evaluate with rolling time-series cross-validation.

---

## 👤 Author

**Ansh Singh**
Electrical Engineer | Smart Metering & Data Analytics

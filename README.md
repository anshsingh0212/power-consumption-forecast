# 📈 Power Consumption Forecasting

> **Multi-model time-series forecasting for smart grid feeder-level energy consumption**
> Compares 7 models across 3 feeder types (Residential / Commercial / Industrial)

---

## 📋 Overview

This project builds a **daily energy consumption forecasting** pipeline for smart grid feeders. One script generates a year of synthetic feeder-level consumption, engineers calendar, lag and rolling features, and compares seven forecasting models per feeder on a chronological train/test split. It also breaks each feeder's load into trend, weekly pattern and residual, and saves charts and metrics for every feeder.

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
- **cooling load**: extra energy for every degree above 22 °C (14, 30 and 60 kWh per degree for the residential, commercial and industrial feeders)
- **public holidays** (about 2.5% of days): residential load rises 6%, commercial falls 25% and industrial falls 20%
- random noise
- occasional outage-style dips (about 2% of days lose 25% of load)

Temperature, humidity and holidays are shared by all three feeders, as they would be in one city. Daily energy correlates with temperature at 0.45 (residential), 0.33 (commercial) and 0.23 (industrial). Humidity is included as a feature but has no effect on load. The data is saved to `data/feeder_daily_energy.csv`.

---

## ⚙️ Feature engineering

| Group | Features |
|---|---|
| Calendar | `day_of_week`, `month`, `day_of_year`, `week_of_year`, `is_weekend`, `quarter`, `is_holiday` |
| Cyclical encoding | `month_sin`, `month_cos`, `dow_sin`, `dow_cos` |
| Weather | `temp_c`, `humidity_pct`, `cooling_degrees` (degrees above 22 °C) |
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
| 7 | SARIMAX | statsmodels, (1,1,1)(1,0,1,7) with cooling degrees and holidays as regressors |

SARIMAX is fitted on the training days, then forecasts one day ahead across the test period with those parameters, the same horizon as the other models.

Every model is scored on **MAE, RMSE, R² and MAPE** on the test period. Each model except SARIMAX is also scored with **5-fold rolling time-series cross-validation** (`CV_MAE`), where each fold trains on all earlier days and tests on the next block.

### 📊 Results

Test-period MAPE from a run of the current code (lower is better):

| Feeder | Baseline (last week) | Ridge | Random Forest | XGBoost | SARIMAX |
|---|---|---|---|---|---|
| Residential | 4.89% | **3.37%** | 3.73% | 4.07% | 3.52% |
| Commercial | 5.94% | 4.07% | **3.94%** | 4.06% | 4.07% |
| Industrial | 5.47% | 3.65% | 3.84% | 3.54% | **3.06%** |

Every model beats the same-day-last-week baseline on the test period. No single model wins everywhere: Ridge is best on the residential feeder, Random Forest on commercial and SARIMAX on industrial.

Cross-validation tells a more cautious story. Its early folds train on only about two months of data, and there the simple baseline is often as good as the models or better. On the industrial feeder, the linear models extrapolate the trend badly in those early folds. With one year of data, the ranking between models is not stable, which is worth knowing before picking one. Full metrics for every model and feeder, including `CV_MAE`, are written to `outputs/all_model_metrics.json`.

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

The tests check that no feature uses the energy of the day being forecast, that hot days use more energy in the generated data, and that the whole pipeline runs with all seven models.

**Configuration:** no environment variables are needed. Feeder parameters are in `generate_feeder_data()`, and the number of days is set in `main()`.

### 📊 Outputs

| File | Contents |
|---|---|
| `data/feeder_daily_energy.csv` | The generated daily feeder data |
| `outputs/decomposition_<feeder>.png` | Observed, trend, weekly and residual components |
| `outputs/forecast_<feeder>.png` | Actual vs XGBoost forecast on the test period, residuals, and MAE and MAPE for all seven models |
| `outputs/model_comparison_<feeder>.csv` | MAE, RMSE, R², MAPE and cross-validated MAE per model |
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
│   └── test_forecast.py # leakage, weather and end-to-end tests (pytest)
├── requirements.txt
└── README.md
```

---

## 🧭 Limitations and next steps

- **The data is synthetic.** The models learn the patterns written into the generator, so the scores show how the pipeline works rather than how it would do on a real feeder.
- **Temperature is used as known on the forecast day.** In live use that would be a weather forecast, which carries its own error.
- **One year of data.** A second year would let the models learn the yearly cycle from more than one example and make the cross-validation results steadier.

Ideas for next steps: run on real feeder data with a weather forecast feed, tune SARIMAX orders automatically, and add prediction intervals.

---

## 👤 Author

**Ansh Singh**
Electrical Engineer | Smart Metering & Data Analytics

# 📈 Power Consumption Forecasting

> Predicting **daily energy demand on three distribution feeders** (residential, commercial
> and industrial) and testing whether statistical and ML models beat a simple "same as last week" guess.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=flat&logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-006ACC?style=flat)
![statsmodels](https://img.shields.io/badge/statsmodels-3F4F75?style=flat)

---

## 📌 Table of contents
- [What this project does](#-what-this-project-does)
- [Results at a glance](#-results-at-a-glance)
- [Architecture](#-architecture)
- [The dataset](#-the-dataset)
- [Features](#-features)
- [Results in detail](#-results-in-detail)
- [Run it yourself](#-run-it-yourself)
- [Project structure](#-project-structure)
- [Limitations](#-limitations)

---

## 🎯 What this project does

A utility needs to know roughly how much energy each feeder will use so it can buy power
and plan the network. This project:

1. **Generates** a year of daily energy data for three feeders.
2. **Decomposes** each series into trend, weekly pattern and noise.
3. **Trains** six models per feeder and compares them with a naive baseline.
4. **Reports** metrics, forecasts and charts for each feeder.

---

## 📊 Results at a glance

Average error (MAPE, lower is better) on the last 73 days of the year:

| Model | Residential | Commercial | Industrial |
|---|--:|--:|--:|
| Baseline (same day last week) | 6.19% | 6.20% | 4.19% |
| Linear Regression | 4.38% | 4.16% | 3.16% |
| Ridge Regression | 4.34% | **4.10%** | 3.16% |
| Random Forest | 5.78% | 5.11% | 3.85% |
| Gradient Boosting | 5.81% | 5.09% | 4.52% |
| XGBoost | 6.91% | 5.11% | 3.58% |
| SARIMA | **4.21%** | 4.23% | **3.13%** |

**The simpler models win.** SARIMA and the linear models beat the baseline and every tree
ensemble on all three feeders. XGBoost on the residential feeder and Gradient Boosting on
the industrial one do worse than the baseline.

![All feeders](assets/all_feeders_overview.png)

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[Generate feeder data<br/>3 feeders × 365 days] --> B[Weekly decomposition]
    A --> C[Feature engineering<br/>calendar · lag · rolling]
    C --> D{Split by time<br/>first 80% / last 20%}
    D -->|train| E[6 models + baseline]
    D -->|test| F[MAE · RMSE · R² · MAPE]
    E --> F
    F --> G[Charts, CSV, JSON]
```

---

## 🗂 The dataset

`src/forecast.py` generates 1,095 rows (3 feeders × 365 days of 2024). Each feeder combines:

- a slow upward **trend**
- a **seasonal** curve that peaks around June
- a **weekly** pattern: residential demand rises 8% at weekends, commercial and industrial demand falls 12%
- random **noise**, plus a 25% drop on about 2% of days to mimic outages

| Feeder | Average per day |
|---|--:|
| F-01 Residential | 0.92 MWh |
| F-02 Commercial | 2.38 MWh |
| F-03 Industrial | 8.39 MWh |

![Decomposition of the residential feeder](assets/decomposition_F-01.png)

---

## 🧩 Features

| Group | Features |
|---|---|
| Calendar | Day of week, month, day of year, week, quarter, weekend and holiday flags |
| Cyclical | Sine and cosine of month and weekday, so December sits next to January |
| Lag | Energy 1, 2, 7, 14 and 28 days earlier |
| Rolling | 7, 14 and 30-day mean; 7 and 30-day standard deviation, all ending the day before |
| Weather | Temperature, humidity |

The split is by date, not random, so the models are always tested on days after the ones
they were trained on. Every forecast is one day ahead.

SARIMA uses none of these features, only the energy series itself, with order (1,1,1) and a
weekly seasonal order of (0,1,1,7).

---

## 📈 Results in detail

Best model for each feeder, by MAPE:

| Feeder | Best model | MAE (MWh) | RMSE (MWh) | R² |
|---|---|--:|--:|--:|
| Residential | SARIMA | 0.036 | 0.051 | 0.09 |
| Commercial | Ridge Regression | 0.091 | 0.122 | 0.48 |
| Industrial | SARIMA | 0.248 | 0.358 | 0.60 |

R² is low on the residential feeder because its day-to-day changes are mostly random noise.
The largest misses are the random outage days, which no model can see coming. The tree
ensembles likely struggle because training stops in mid-October, so they have never seen a
November or December.

![Industrial feeder forecast](assets/forecast_F-03.png)

---

## 🚀 Run it yourself

```bash
git clone https://github.com/anshsingh0212/power-consumption-forecast.git
cd power-consumption-forecast
pip install -r requirements.txt

python src/forecast.py    # about 15 seconds
```

The run creates, in `outputs/`:

| File | Contents |
|---|---|
| `forecast_F-0X.png` | Actual vs predicted, residuals and model comparison |
| `decomposition_F-0X.png` | Trend, weekly pattern and residual |
| `all_feeders_overview.png` | All three feeders over the year |
| `model_comparison_*.csv` | Metrics per feeder |
| `all_model_metrics.json` | All metrics in one file |

---

## 📁 Project structure

```
power-consumption-forecast/
├── src/forecast.py      # data generation, features, models, charts
├── assets/              # charts used in this README
├── requirements.txt
├── data/                # created on run (not committed)
└── outputs/             # created on run (not committed)
```

---

## 🚧 Limitations

- **Only one year of data.** No model sees a full seasonal cycle in training.
- **Weather is the same day's actual value.** A live forecast would need predicted weather.
- **The data is synthetic**, and its weather and holiday columns do not influence demand.

---

## 👤 Author

**Ansh Singh** · Electrical Engineer, Smart Metering & Data Analytics
[LinkedIn](https://linkedin.com/in/anshsingh-data) · [Email](mailto:anshsingh2022@gmail.com)

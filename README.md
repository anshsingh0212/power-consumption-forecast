# 📈 Power Consumption Forecasting

> Predicting **daily energy demand on three distribution feeders** (residential, commercial
> and industrial) and testing whether ML models beat a simple "same as last week" guess.

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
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
3. **Trains** five models per feeder and compares them with a naive baseline.
4. **Reports** metrics, forecasts and charts for each feeder.

---

## 📊 Results at a glance

Average error (MAPE, lower is better) on the last 73 days of the year:

| Model | Residential | Commercial | Industrial |
|---|--:|--:|--:|
| Baseline (same day last week) | 6.19% | 6.20% | 4.19% |
| Linear Regression | 3.68% | **4.07%** | 2.84% |
| Ridge Regression | **3.62%** | 4.12% | 2.78% |
| Random Forest | 3.76% | 4.55% | 2.84% |
| Gradient Boosting | 5.06% | 5.20% | 3.03% |
| XGBoost | 4.44% | 4.40% | **2.77%** |

Every model beats the baseline, and simple linear models match or beat the tree ensembles
on two of the three feeders. These scores are somewhat optimistic; see
[Limitations](#-limitations).

![All feeders](assets/all_feeders_overview.png)

---

## 🏗 Architecture

```mermaid
flowchart LR
    A[Generate feeder data<br/>3 feeders × 365 days] --> B[Weekly decomposition]
    A --> C[Feature engineering<br/>calendar · lag · rolling]
    C --> D{Split by time<br/>first 80% / last 20%}
    D -->|train| E[5 models + baseline]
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
| Rolling | 7, 14 and 30-day mean; 7 and 30-day standard deviation |
| Weather | Temperature, humidity |

The split is by date, not random, so the models are always tested on days after the ones
they were trained on.

---

## 📈 Results in detail

Best model for each feeder, by MAPE:

| Feeder | Best model | MAE (MWh) | RMSE (MWh) | R² |
|---|---|--:|--:|--:|
| Residential | Ridge Regression | 0.031 | 0.043 | 0.37 |
| Commercial | Linear Regression | 0.089 | 0.118 | 0.51 |
| Industrial | XGBoost | 0.217 | 0.321 | 0.68 |

The largest misses are the random outage days, which no model can see coming.

![Industrial feeder forecast](assets/forecast_F-03.png)

---

## ▶️ Run it yourself

```bash
git clone https://github.com/anshsingh0212/power-consumption-forecast.git
cd power-consumption-forecast
pip install -r requirements.txt "pandas<3"

python src/forecast.py    # about 15 seconds
```

`pandas<3` matters: the script uses `fillna(method=...)`, which pandas 3 removed.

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

## ⚠️ Limitations

- **The rolling features include the day being predicted**, which leaks part of the answer.
  With the windows shifted back one day, the best MAPE becomes 4.34% (residential), 4.10%
  (commercial) and 3.16% (industrial). Linear models then win on all three feeders, and
  XGBoost does worse than the baseline on the residential one.
- **Weather is the same day's actual value.** A live forecast would need predicted weather.
- **The data is synthetic**, and its weather and holiday columns do not influence demand.
- **SARIMA is not implemented yet.** It is imported and mentioned in the script, but not trained.

---

## 👤 Author

**Ansh Singh** · Electrical Engineer, Smart Metering & Data Analytics
[LinkedIn](https://linkedin.com/in/anshsingh-data) · [Email](mailto:anshsingh2022@gmail.com)

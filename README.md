<div align="center">

# ⏳ TimeFlow v1

### The first version of a forecasting web app for people who do not model data

<img src="https://img.shields.io/badge/FastAPI-engine-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI engine"> <img src="https://img.shields.io/badge/statsmodels-ETS%2C%20ARIMA-1F2937?style=for-the-badge" alt="statsmodels ETS, ARIMA"> <img src="https://img.shields.io/badge/scikit--learn-random%20forest-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn random forest"> <img src="https://img.shields.io/badge/Chart.js-dashboard-FF6384?style=for-the-badge&logo=chartdotjs&logoColor=white" alt="Chart.js dashboard">

[Journey](docs/JOURNEY.md) &nbsp;|&nbsp; [v2](https://github.com/chaechae618/timeflow-v2) &nbsp;|&nbsp; [hard](https://github.com/chaechae618/time-app_hard)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| A forecast is only useful to a non-specialist if the tool picks the model and says how far to trust it | CSV in, diagnosis, ETS, ARIMA and a lag random forest weighted by held-out error, and a dashboard with decomposition and backtest | Hidden-horizon test on 5 public series: MASE **0.968** vs **1.521** seasonal naive<br>Wins **13 of 15** forecasts, the best of the three versions |

| | |
|---|---|
| Context | Hongik University, Time Series Analysis course, assignment 1 (forecasting web app), April 2026 |
| My role | Everything: engine, API, front end, deployment |
| Stack | FastAPI, statsmodels, scikit-learn, Chart.js |

## 📌 Overview

A web app that turns one uploaded CSV into a forecast without any modelling knowledge.
It detects frequency and season length, normalises the series, decomposes it with STL, fits ETS, ARIMA and a lag-feature random forest, blends them by out-of-sample error and returns the forecast with an interval, metrics, ACF diagnostics and a rolling backtest.

This is the first of three versions.
[time-app_hard](https://github.com/chaechae618/time-app_hard) hardened the input handling and [timeflow-v2](https://github.com/chaechae618/timeflow-v2) is the submitted version; [docs/JOURNEY.md](docs/JOURNEY.md) covers this version and the full story is in timeflow-v2.

On a hold-out test over five public series this version's ensemble reaches **mean MASE 0.968 against 1.521 for the seasonal naive forecast** and beats it in **13 of 15** forecasts, the best of the three versions.

## 💡 Why this exists

> 🗂️ *A spreadsheet of monthly numbers, a deadline, and no statistician on the team.*

Forecasting tools assume the user knows the frequency of their data, whether it is seasonal and which model fits. The course asked for a forecasting web app, and I aimed it at engineers in semiconductor and automotive teams who hold production or demand series but do not model them.

For them the product is a pipeline that makes the routine decisions, shows what it decided and reports how far to trust the result.

**The question:** can a small classical ensemble, run on a free server, beat the simplest honest baseline on data it has never seen?

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    U(["📄 CSV upload"]):::input --> DG["🩺 Diagnose<br/>frequency, gaps, season"]:::rule
    DG --> RV["📏 RevIN<br/>one scale for every model"]:::rule
    RV --> M1["📉 ETS"]:::ai
    RV --> M2["🔁 ARIMA"]:::ai
    RV --> M3["🌲 Random forest on lags"]:::ai
    M1 & M2 & M3 --> SC["🧪 Out-of-sample sMAPE<br/>on the last points"]:::rule
    SC --> EN["⚖️ Weighted ensemble<br/>plus interval"]:::ai
    EN --> DB["📊 Dashboard<br/>forecast, STL, ACF, backtest"]:::out
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| ETS, ARIMA and a lag-feature random forest | Deep models | Uploads are short; the free deployment has 512 MB of memory and no GPU |
| XGBoost removed from the deployed engine | Keep it | Memory on the free plan. The earlier README still listed it; this one does not |
| RevIN normalisation before every model | Fit on raw values | One scale for all models makes their errors comparable for weighting |
| Weight models by out-of-sample sMAPE | Pick the single best model | Rankings change from series to series; a blend is rarely the worst |
| STL and ACF shown to the user | Forecast only | The user should see trend and seasonality before trusting a forecast |

## 🚀 Quick start

    pip install -r requirements.txt
    uvicorn main_redesigned:app --port 8002
    # open http://localhost:8002 and upload a CSV with a date column and a value column

## 📊 Evaluation

> [!IMPORTANT]
> v1 beats the seasonal naive rule on **13 of 15** hidden forecasts (MASE **0.968** vs **1.521**), and later turned out to be the strongest of the three versions.

The dashboard's backtest panel refits a plain additive-trend ETS model, not the ensemble, so it does not test the forecast on screen.
`eval/holdout_benchmark.py` runs this repository's `run_pipeline` on five public statsmodels series with the last horizon hidden, three origins each, and scores the ensemble with MASE (error divided by the in-sample error of the seasonal naive rule).

    python eval/holdout_benchmark.py

| Series | Ensemble MASE | Seasonal naive MASE | Ensemble wins |
|---|---|---|---|
| CO2, monthly | 0.860 | 1.092 | 3/3 |
| El Nino sea surface temperature, monthly | 0.717 | 0.889 | 3/3 |
| US real GDP, quarterly | 0.958 | 1.984 | 2/3 |
| Sunspots, yearly | 1.630 | 2.697 | 3/3 |
| Nile flow, yearly | 0.678 | 0.941 | 2/3 |
| **Mean over 15 forecasts** | **0.968** | **1.521** | **13/15** |

The same benchmark gives time-app_hard identical numbers (its forecasting core is unchanged) and timeflow-v2 a worse mean of 1.236; the cause is explained in the timeflow-v2 README.
Five series are enough to compare versions, not to rank against published systems.

## 🔭 What came next

1. [time-app_hard](https://github.com/chaechae618/time-app_hard): honest gap reporting, raw-data ACF, optional news and LLM commentary.
2. [timeflow-v2](https://github.com/chaechae618/timeflow-v2): seasonal naive reference and MASE in the UI; the submitted version.
3. Open item for all versions: make the backtest panel evaluate the ensemble itself.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `forecast_engine_real.py` | Diagnosis, normalisation, STL, three models, ensemble, metrics, ACF, backtest |
| `main_redesigned.py` | FastAPI app |
| `index_redesigned.html` | Dashboard |
| `eval/holdout_benchmark.py` | Hold-out benchmark and its result file |
| `docs/JOURNEY.md` | Notes on this version |

## 🧠 What I learned

Fitting the deployment's memory limit decided the model list more than accuracy did, and the README had to follow the code, not the plan.
This simple version turned out to forecast best of the three, which I only learned by testing all versions the same way.

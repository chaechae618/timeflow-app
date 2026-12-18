# TimeFlow v1: how the first version came together

The full story across all three versions is in [timeflow-v2/docs/JOURNEY.md](https://github.com/chaechae618/timeflow-v2/blob/main/docs/JOURNEY.md).

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Literature | What do automated forecasting pipelines share? | Classical models, combination and diagnostics beat model novelty on short series | Classical ensemble with visible diagnostics |
| 2. Engine | Which models fit the deployment? | ETS, ARIMA, lag random forest; XGBoost dropped for memory | Blend by out-of-sample error |
| 3. Dashboard (April 10, 2026) | What must the user see? | Forecast with interval, STL, ACF, rolling backtest | Handle messy uploads (time-app_hard) |
| 4. Hold-out benchmark (December 2026) | How good is the shown forecast? | MASE 0.968 against 1.521 for seasonal naive, 13 of 15 wins, best of the three versions | Keep this engine as the reference for later versions |

## Choosing the models

Ten papers on automated forecasting pointed to classical models and model combination for short business series.
The deployment target, Render's free plan, made the decision firm: no GPU and 512 MB of memory.
XGBoost was in the first plan and in the first README, but the deployed engine accepts only ETS, ARIMA and a random forest on lag features and ignores any other request.

## Weighting and normalisation

Every model sees the series after RevIN normalisation, so their errors are on one scale.
Each model is scored on the last few points it did not see, and the ensemble weight is the inverse of that sMAPE.
On this version's model set the weighting works well; on timeflow-v2's set the same rule turned out to flatten the weights on smooth series, which is where the later version lost accuracy.

## What the backtest panel measures

The panel refits a plain additive-trend ETS on three rolling windows.
It shows how forecastable the series is, but it is not the ensemble's own error, so the hold-out benchmark in `eval/` was added to measure the ensemble directly.

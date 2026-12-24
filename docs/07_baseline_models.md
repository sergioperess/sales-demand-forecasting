# Baseline Forecasting Models

## Objective
Establish reproducible reference forecasts for daily sales at the store and product-family level before fitting machine learning models.

## Evaluation design
Use a fixed-origin, 15-calendar-day validation window within the development dataset. If the existing final holdout starts on 2017-08-01, the proposed internal validation window is 2017-07-17 through 2017-07-31, with forecast origin 2017-07-16. If an earlier cutoff was already defined, preserve it and derive the internal window from that cutoff. Keep the final holdout untouched. All predictions must use sales observed on or before the origin; do not update with validation actuals. Use the same observed validation keys for each method. For an operational forecast, the future key grid must be known in advance; the observed validation keys here define an offline scoring exercise.

## Methods
- Naive: repeat the last observed sales value for each series.
- Seasonal naive (weekly): repeat the sales for the same weekday from the seven calendar days ending at the forecast origin. Repeat that pattern for all 15 target dates. If the required weekday is absent, use the naive forecast and flag the fallback.
- Historical mean (7 days): use the mean of available observed sales within the last seven calendar days, fixed across the horizon. If that window has no observations, use the naive forecast and flag the fallback.

## Metrics
MAE = sum of absolute errors / number of observations. RMSE = square root of mean squared errors. WAPE (%) = 100 * sum of absolute errors / sum of absolute actual sales. WAPE is undefined when the denominator is zero. Sales are not revenue; aggregate errors combine product families measured in potentially different units. Report overall and segment-level results, with common scoring rows and fallback counts.

## Validation checks
- Forecast keys are unique and match the observed validation keys.
- Historical data end at or before the fixed origin.
- Predictions are generated before joining validation actuals.
- All three methods are scored on identical rows.
- Missing historical weekdays and empty recent windows are flagged rather than silently replaced by zero.
- If a series has no history, investigate and define an explicit cold-start policy before scoring.

## Evaluation Results

Reported results for the fixed-origin 15-day internal validation experiment (July 17-31, 2017, according to the lesson design).

| Model | MAE | RMSE | WAPE (%) | Fallback rows | Fallback (%) |
|---|---:|---:|---:|---:|---:|
| seasonal_naive | 67.2037 | 271.959 | 14.3113 | 0 | 0 |
| mean_7 | 98.9536 | 351.894 | 21.0726 | 0 | 0 |
| naive | 196.078 | 677.843 | 41.7556 | 0 | 0 |

### Key findings

- Seasonal Naive achieved the lowest MAE, RMSE and WAPE.
- Its MAE was 65.73% lower than Naive and 32.09% lower than Historical Mean (7 days).
- Historical Mean outperformed Naive on all three metrics.
- The results support the weekly seasonality hypothesis from the exploratory analysis, without establishing generalization.
- The large RMSE-to-MAE ratios suggest heterogeneous error magnitudes.
- No fallback rows were reported. Neither Seasonal Naive nor Historical Mean needed the Naive fallback in this evaluation.

### Selected benchmark

Seasonal Naive is the primary benchmark for subsequent machine learning experiments: MAE 67.2037, RMSE 271.959 and WAPE 14.3113%. Compare future models using identical evaluation keys, horizons and metrics.

### Evidence and remaining checks

The aggregate metrics and fallback counts were supplied by the project author. Evaluated row count, forecast coverage and family-level results have not been independently verified or supplied with this report. Segment-level findings remain pending; no values are invented. The original evaluation design and holdout reservation are retained.

## Limitations and next steps
One internal window is an initial benchmark, not proof of generalization. Use multiple chronological origins in later evaluation. Zero actuals remain valid observations; missing dates are not equivalent to zero sales. The final holdout must remain reserved. Future machine learning models should be compared on the same forecast horizon and evaluation rows.

## References
- https://otexts.com/fpp3/toolbox.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_error.html
- https://scikit-learn.org/stable/modules/generated/sklearn.metrics.root_mean_squared_error.html

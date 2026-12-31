# Model Evaluation and Error Diagnostics

Sales Intelligence Platform | Lesson 13 | 2026-12-30

## Objective

Evaluate forecasting accuracy, directional bias, segment-level error, forecast-horizon effects, and computational trade-offs using the out-of-sample predictions produced in Lesson 11. The fixed forecast horizon is 15 days, and the final holdout beginning on 2017-08-01 remains reserved. Lesson 12 tuning results are now available; the diagnostics below still use the original Lesson 11 predictions.

## 1. Backtesting reference (reported results)

| Model | Fold 1 WAPE (%) | Fold 2 WAPE (%) | Fold 3 WAPE (%) |
|---|---:|---:|---:|
| Random Forest | 16.6694 | 13.0905 | 14.2823 |
| XGBoost | 17.3685 | 14.4392 | 15.3798 |
| Seasonal Naive | 16.4543 | 17.7040 | 14.3113 |
| Linear History | 22.6562 | 17.6400 | 18.5119 |

| Model | Mean WAPE (%) | Sample SD (pp) | Worst WAPE (%) | Pooled WAPE (%) | Gain vs baseline (%) | Fit time (s) |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 14.6807 | 1.8224 | 16.6694 | 14.6565 | 9.1344 | 2312.4572 |
| XGBoost | 15.7291 | 1.4956 | 17.3685 | 15.7095 | 2.6453 | 301.7895 |
| Seasonal Naive | 16.1565 | 1.7159 | 17.7040 | 16.1854 | 0.0000 | 0.0000 |
| Linear History | 19.6027 | 2.6801 | 22.6562 | 19.5742 | -21.3299 | 65.5016 |

Random Forest won two of three folds against Seasonal Naive; XGBoost and Linear History each won one. The improvement of Random Forest was concentrated in fold 2. XGBoost had the lowest sample standard deviation and required approximately 86.95% less fit time than Random Forest. These are preliminary observations from three windows, not final holdout results. Differences between the original single-window experiments and the backtesting configurations remain to be reconciled.

## 2. Evaluation protocol

- Use `reports/backtest_predictions.csv` and `reports/backtest_folds.csv` from Lesson 11. Expected prediction keys: fold, date, store_nbr, family, model. Check uniqueness, equivalent records and actuals, finite non-negative sales and clipped predictions, and matching validation dates. No holdout rows may enter the analysis.
- Set signed error to `prediction - sales`: positive means overforecast, negative means underforecast. Keep raw predictions separate from clipped predictions.
- MAE = sum(abs(error)) / n; RMSE = sqrt(sum(error^2) / n); WAPE = 100 * sum(abs(error)) / sum(abs(actual)). Bias (%) = 100 * sum(error) / sum(abs(actual)). WAPE and percentage bias are undefined when the denominator is zero.
- Pooled metrics use all observations, not simple averages of fold metrics. Report mean fold WAPE separately. Aggregated daily errors may cancel across series; do not confuse aggregate accuracy with store-family accuracy.
- Compare models on exactly the same records and consistent post-processing. Do not mix tuned scores with original predictions. Search results are selection estimates on reused validation windows, not independent test performance. Use the same SD convention when comparing results (`ddof=1` for sample SD; scikit-learn CV reports population SD).

## 3. Diagnostic results

| Diagnostic | Result |
|---|---|
| Pooled MAE and RMSE by model | Random Forest: MAE=70.2698, RMSE=251.5586; XGBoost: MAE=75.3186, RMSE=265.3721; Seasonal Naive: MAE=77.6002, RMSE=310.8435; Linear History: MAE=93.8476, RMSE=289.8439 |
| Signed bias by model | Random Forest: +1.9918%; XGBoost: +1.8394%; Seasonal Naive: -0.7320%; Linear History: +5.1841% |
| Largest family error contribution | GROCERY I: 24.2221% |
| Largest store error contribution | Store 44: 3.6568% |
| Error by forecast horizon (days 1-15) | Random Forest: best day 8 (11.8068%), worst day 2 (19.7980%); XGBoost: best day 8 (13.1974%), worst day 2 (20.0839%); Seasonal Naive: best day 8 (12.9482%), worst day 2 (22.7992%); Linear History: best day 4 (16.1391%), worst day 7 (22.2232%) |
| Daily aggregated WAPE | Random Forest: 5.4060%; XGBoost: 5.4192%; Seasonal Naive: 7.7233%; Linear History: 7.4361% |
| Paired family-level RF vs Seasonal Naive improvement | 12/33 wins (36.36%); 21 losses; 0 ties; net absolute error reduction 587,827.19 |
| Tuned model comparison | RF best mean WAPE 14.533614%; XGBoost best 15.905890%; equivalent segment diagnostics pending |

Random Forest leads pooled MAE, RMSE and WAPE. Seasonal Naive has the smallest absolute bias. Three models share the best horizon day 8 and worst day 2; this suggests shared period effects, not a proven cause or monotonic horizon trend. Daily aggregation lowers WAPE through cancellation, not improved individual forecasts. Random Forest wins only 12 families but reduces net absolute error by 587,827.19 across all families; the magnitude of gains matters more than win count. A hybrid strategy would require independent temporal validation.

For families and stores, retain total actual volume, absolute error, WAPE, bias, and share of model-wide absolute error. Interpret zero-volume groups using absolute errors rather than percentage metrics. A small-volume group can have very high WAPE without being a major contributor to the total error.

## 4. Commercial error analysis (reported results)

| Indicator | Segment | Value |
|---|---|---:|
| Highest family WAPE | BOOKS | 6,216.398% |
| Highest family absolute error | GROCERY I | 1,364,899 |
| Highest family error contribution | GROCERY I | 24.2221% |
| Highest store WAPE | Store 32 | 36.1784% |
| Highest store absolute error | Store 44 | 206,058.5541 |
| Highest family overforecast bias | BOOKS | +6,207.593% |

BOOKS predicted volume was approximately 63.08 times observed volume. Low volume, intermittent demand and zero-sales frequency are hypotheses, not confirmed causes. Inspect actual and predicted totals, zero-sales frequency and performance across models before changing the forecasting strategy. Do not exclude BOOKS merely because its WAPE is high.

GROCERY I contributes nearly one quarter of total absolute error. A hypothetical 20% reduction in its absolute error, with all other errors and actual sales unchanged, would reduce pooled WAPE from 14.6565% to approximately 13.9465%. This is a sensitivity calculation, not an achieved improvement.

Store 44 has WAPE 9.9663%, bias -0.9158%, and error contribution 3.6568%. Store 32 has the highest relative error. Prioritize Store 44 and GROCERY I for absolute error reduction, Store 32 for relative accuracy, and BOOKS for extreme overforecast investigation. Among the ten stores ranked by absolute error, Store 49 has the largest positive bias (+6.1022%) and Store 40 the most negative bias (-2.9562%); these are not global bias rankings.

## 5. Tuning context and limitations

Lesson 12 reported RF configuration 1 at 14.533614% mean WAPE and configuration 2 at 14.546318%, with mean fit times of 2667.12 and 551.51 seconds respectively. Configuration 2 is a provisional efficiency candidate. Original XGBoost (15.7291%) outperformed the best tested tuned XGBoost (15.905890%). Comparisons require equivalent experimental conditions. No tuned segment-level predictions or independent holdout results have been supplied. Observed errors do not establish financial losses or stockouts. Sales totals combine product families and are not revenue.

## 6. Model selection criteria

Primary criterion: mean fold WAPE on identical validation windows, with pooled WAPE, worst-fold WAPE, sample SD, signed bias, segment diagnostics, and training cost as complementary evidence. Random Forest is the current accuracy candidate; XGBoost is the computational-efficiency candidate. Seasonal Naive remains the benchmark. Final selection and independent holdout evaluation are pending. Do not select hyperparameters based on final holdout outcomes.

## 7. Artifacts

- `notebooks/12_model_evaluation.ipynb`
- `reports/model_evaluation.csv`
- `reports/model_error_by_family.csv`
- `reports/model_error_by_store.csv`
- `reports/model_error_by_horizon.csv`
- `reports/model_error_daily.csv`
- `reports/model_family_baseline_comparison.csv`
- `reports/model_granularity_comparison.csv`
- `reports/model_commercial_analysis.csv`
- `reports/model_store_bias_analysis.csv`

These are planned output paths, not verified local files. Existing Lesson 11 and 12 artifacts must be preserved.

Additional diagnostic exports: `model_diagnostic_results.csv`, `model_pooled_metrics.csv`, `model_horizon_summary.csv`, `model_family_win_summary.csv`, `model_daily_wape_analysis.csv` (under `reports/`). Results reported on 2026-12-31; local files and raw predictions were not independently audited.

## References

- https://otexts.com/fpp3/toolbox.html (sections on forecast accuracy and residual diagnostics)
- https://scikit-learn.org/stable/modules/model_evaluation.html

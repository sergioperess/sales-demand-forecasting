# Final Model Selection and Holdout Evaluation

Sales Intelligence Platform | Lesson 14 | 2026-12-31

## Objective
Freeze a defensible forecasting configuration using development evidence, then evaluate it once against a fixed-origin Seasonal Naive benchmark on the reserved 15-day window. This document records the evaluation protocol and the final holdout metrics reported by the project author.

## 1. Development evidence

| Candidate | Mean fold WAPE (%) | Notes |
|---|---:|---|
| RF1 | 14.533614 | Lowest reported tuning score; mean fit 2667.12 s |
| RF2 | 14.546318 | Mean fit 551.51 s; selected efficiency candidate |
| Original Random Forest | 14.6807 | Pooled WAPE 14.6565%; sample SD 1.8224 pp |
| Original XGBoost | 15.7291 | Pooled WAPE 15.7095%; sample SD 1.4956 pp |
| Best tuned XGBoost | 15.905890 | Worse than original XGBoost |
| Seasonal Naive | 16.1565 | Pooled WAPE 16.1854%; benchmark |
| Linear History | 19.6027 | Pooled WAPE 19.5742% |

RF2 is 0.012704 percentage points above RF1 and its reported mean fit time is approximately 79.32% lower. The proposed rule is to select the fastest RF candidate within 0.1 percentage points of the best mean validation WAPE. This tolerance is experimental, not a business-approved threshold. All comparisons depend on equivalent features, preprocessing, folds and clipping. Tuned segment-level error and bias have not been reported. Lesson 13 diagnostics for the original models have been completed. Those diagnostics describe the original backtesting models, not RF2.

## 2. Final test protocol

- Development: dates through 2017-07-31; forecast origin: 2017-07-31.
- Final retrospective holdout: 2017-08-01 through 2017-08-15 inclusive, using labeled dates in `train_clean.csv`, not Kaggle's unlabeled test file.
- Forecast all 15 days from the same origin; no actual sales from August are allowed in features, fitting, imputation or fallback computation.
- Candidate RF2: 30 trees, max_depth 16, min_samples_leaf 10, max_features 0.5, max_samples 0.1, bootstrap=True, random_state=42, n_jobs=2. Use the exact verified Lesson 11/12 feature set and pipeline. The supplied script assumes the four historical features and four categorical features documented in Lesson 11. It audits parity with the last validation window before proceeding. Stop and reconcile any difference rather than changing features silently.
- Use calendar date offsets for lag 15 and 28. Seven-day rolling mean and sample SD use t-21 through t-15 inclusive (min_periods=7). No future promotion feature is assumed. Baseline repeats the last observed weekday, with training-only segment median then global median fallback.
- Freeze selection, keys, preprocessing, clipping and evaluation criteria before inspecting holdout metrics. Compare exactly the same store-family-date records. Use nonnegative predictions for both candidates. Do not tune based on test outcomes.
- Primary test metric: pooled WAPE. Secondary: MAE, RMSE, signed bias (prediction minus actual), records, fallback counts and fit time. Relative improvement = 100 * (baseline WAPE - candidate WAPE) / baseline WAPE, undefined if baseline WAPE is zero.

## 3. Final holdout results

| Model | MAE | RMSE | WAPE (%) | Bias (%) | Records | Fit time (s) | Fallback rows | Gain vs baseline (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Seasonal Naive | 98.6950 | 357.2463 | 21.2181 | +2.1110 | 26,730 | 0.0000 | 0 | 0.0000 |
| Random Forest RF2 | 78.4806 | 272.0591 | 16.8723 | -0.8495 | 26,730 | 761.2363 | 0 | 20.4816 |

Source: user-reported holdout results. RF2 reduced WAPE by 4.3458 percentage points, or 20.4816% relative to the benchmark. MAE decreased by approximately 20.48% and RMSE by 23.84%. Training took approximately 12 minutes and 41 seconds. Both models reported the same record count and zero fallback rows. Identical keys, audit logs, feature parity and saved configuration have not been independently verified from the metrics table alone.

### 3.1 Generalization analysis

| Model | Mean validation WAPE (%) | Holdout WAPE (%) | Difference (pp) | Relative increase (%) |
|---|---:|---:|---:|---:|
| Random Forest RF2 | 14.546318 | 16.8723 | +2.325982 | 15.99 |
| Seasonal Naive | 16.1565 | 21.2181 | +5.0616 | 31.33 |

Both models experienced higher errors on the final window. RF2 deteriorated less than the baseline. The comparison uses a mean across three validation folds versus one holdout window; it does not establish the cause of the increase or rule out overfitting.

### 3.2 Final decision and commercial interpretation

The reported results support retaining RF2 as the candidate for deployment. It achieved lower MAE, RMSE and WAPE and a smaller absolute signed bias than Seasonal Naive. RF2 slightly underforecast total sales, while the benchmark overforecast. Net bias can conceal offsetting segment errors. The reported improvement is a reduction in forecasting error, not a measured financial or inventory benefit. Retain Seasonal Naive as an operational benchmark and monitor segment-level errors, bias and drift. Do not retune using the final holdout.

## 4. Interpretation and limitations

The favorable reported test result supports generalization to this window only; it does not establish production performance. A worse result must be reported without retuning on the same window. Reconsideration would require a new independent evaluation period. The prior exploratory work may have exposed some aggregate information from the reserved dates; disclose this limitation rather than claiming a fully blind external test. Only three development folds and one final 15-day window are available. Sales volume is not revenue. A serialized model still requires feature preparation and an operational forecast-origin contract.

## 5. Expected artifacts

- `notebooks/13_final_model_selection.ipynb` (optional analysis notebook)
- `src/final_holdout.py`
- `reports/final_selection.json`
- `reports/holdout_results.csv`
- `reports/holdout_predictions.csv`
- `models/final_rf2.joblib` (keep local; load only trusted artifacts)

These paths are expected outputs, not verified results. Preserve all previous documentation and reports. The reported metrics are recorded above; confirm the saved configuration, audit output and artifact availability locally.

## References

- https://otexts.com/fpp3/accuracy.html
- https://scikit-learn.org/stable/common_pitfalls.html
- https://scikit-learn.org/stable/model_persistence.html

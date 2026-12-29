# XGBoost Regressor

## 1. Objective

Evaluate whether gradient-boosted decision trees improve sales forecasting accuracy over the existing baselines, linear regression, and Random Forest.

## 2. Algorithm Overview

XGBoost builds an additive ensemble of trees sequentially. Each new tree seeks to reduce the objective using gradient information from the current predictions. Shrinkage and regularization help control model complexity.

## 3. Experimental Protocol

Reuse the established chronological split, fixed 15-day forecast horizon, validation rows, and leakage-safe features. Fit preprocessing exclusively on training data. Preserve the final holdout. Verify equivalent target rows, forecast origins, and postprocessing before comparing models. A pilot on a subset is a separate experiment.

## 4. Proposed Initial Configuration

| Parameter | Value |
|---|---:|
| objective | reg:squarederror |
| n_estimators | 100 |
| learning_rate | 0.05 |
| max_depth | 5 |
| min_child_weight | 10 |
| subsample | 0.8 |
| colsample_bytree | 0.8 |
| reg_lambda | 1 |
| reg_alpha | 0 |
| tree_method | hist |
| random_state | 42 |
| n_jobs | 2 |

These values are proposed for an initial CPU experiment, not confirmed training settings or optimized parameters. Record the actual settings, package version, and runtime.

## 5. Evaluation

| Metric | Raw predictions | Clipped predictions |
|---|---:|---:|
| MAE | 80.013877 | 79.947795 |
| RMSE | 247.768595 | 247.767211 |
| WAPE (%) | 17.039279 | 17.025206 |
| R2 | 0.962547 | 0.962547 |
| Training time (s) | 73.148852 | 73.148852 |

Negative predictions were replaced with zero, not removed. For non-negative actual sales, this reduces the absolute and squared errors of every negative prediction and leaves other predictions unchanged. MAE fell by approximately 0.0826%, RMSE by 0.0006%, and WAPE by 0.014073 percentage points. R2 is unchanged at the reported precision. Both variants use the same trained model; clipping requires no retraining. The negative prediction count and magnitude remain pending. Training-sample metrics remain pending.

## 6. Model Comparison

| Model | MAE | RMSE | WAPE (%) | Gain vs baseline (%) |
|---|---:|---:|---:|---:|
| seasonal_naive | 67.2037 | 271.9586 | 14.3113 | 0.0000 |
| random_forest | 75.5952 | 251.4113 | 16.0983 | -12.4867 |
| xgboost_clipped | 79.9478 | 247.7672 | 17.0252 | -18.9635 |
| xgboost_raw | 80.0139 | 247.7686 | 17.0393 | -19.0618 |
| linear_history | 81.1826 | 238.2337 | 17.2882 | -20.8009 |
| mean_7 | 98.9536 | 351.8941 | 21.0726 | -47.2443 |
| naive | 196.0782 | 677.8426 | 41.7556 | -191.7671 |
| linear_calendar | 274.8598 | 710.9605 | 58.5325 | -308.9954 |

Relative WAPE gain = (baseline WAPE - model WAPE) / baseline WAPE * 100. Negative values indicate deterioration. Raw and clipped predictions are two variants of the same model, not independently trained algorithms. Comparisons remain conditional on identical validation keys, targets, forecast origins, horizons and feature availability.

## 7. Generalization and Business Analysis

Training-sample metrics, gain-based feature importance, highest family WAPE, highest cumulative absolute error and highest sales volume: pending. Compare training and validation distributions before diagnosing overfitting. WAPE is undefined for a group with zero total observed sales. Feature importance does not establish causality.

## 8. Artifacts

Input: `reports/random_forest_results.csv`.

Planned outputs (local export not verified):
- `reports/xgboost_results.csv`
- `reports/xgboost_gain_analysis.csv`
- `reports/xgboost_importance.csv`
- `reports/xgboost_family_performance.csv`
- `reports/xgboost_commercial_analysis.csv`
- `reports/xgboost_generalization.csv`

## 9. Limitations and Next Steps

Confirm actual hyperparameters, package version, feature set, preprocessing and validation equivalence. Complete the generalization and family analyses. Use temporal backtesting before hyperparameter tuning and preserve the final holdout for independent evaluation. No local notebook or repository execution has been verified.

## 10. Key Findings

- Seasonal Naive leads MAE and WAPE; Linear History leads RMSE.
- Random Forest has the lowest WAPE among the evaluated machine learning models.
- XGBoost Clipped improves WAPE over Linear History by approximately 1.52%, but remains worse than Random Forest and Seasonal Naive.
- Clipping improves error metrics slightly and respects the non-negative sales constraint.
- Training took approximately 73.15 seconds. Higher model complexity did not guarantee better forecasting accuracy.

## References

- [XGBoost parameters](https://xgboost.readthedocs.io/en/stable/parameter.html)
- [Python introduction](https://xgboost.readthedocs.io/en/stable/python/python_intro.html)

# Hyperparameter Tuning

## Objective
Evaluate Random Forest and XGBoost configurations using expanding-window temporal validation and mean fold WAPE. Preserve the final holdout and balance predictive performance, temporal stability and computational cost.

## Methodology
The established backtesting protocol uses three consecutive 15-day validation windows: June 17–July 1, July 2–16 and July 17–31, 2017. The final holdout starts on August 1, 2017. Preprocessing must be fitted independently within each training fold, and features must be available at the fixed forecast origin. Comparisons require identical validation records, feature sets, preprocessing and clipping rules.

RandomizedSearchCV was used with negative WAPE as the selection score. The proposed implementation uses random_state=42, refit=False and non-negative predictions. The actual search logs confirm three Random Forest candidates and two XGBoost candidates, with three folds each (15 fits in total). Grid Search was introduced as a theoretical alternative; no exhaustive grid search results were reported.

## Historical reference (single validation window)
| Model | WAPE (%) |
|---|---:|
| Seasonal Naive | 14.311290 |
| Random Forest | 16.098300 |
| XGBoost Clipped | 17.025206 |

These historical results are not directly comparable to a multi-window average.

## Backtesting reference (three folds)
| Model | Mean WAPE (%) | Sample SD (pp) | Pooled WAPE (%) | Training time (s) |
|---|---:|---:|---:|---:|
| Random Forest | 14.6807 | 1.8224 | 14.6565 | 2312.4572 |
| XGBoost | 15.7291 | 1.4956 | 15.7095 | 301.7895 |
| Seasonal Naive | 16.1565 | 1.7159 | 16.1854 | 0 |
| Linear History | 19.6027 | 2.6801 | 19.5742 | 65.5016 |

## Random Forest search
| Parameter | RF1 | RF2 | RF3 |
|---|---:|---:|---:|
| n_estimators | 50 | 30 | 50 |
| max_depth | 16 | 16 | 16 |
| min_samples_leaf | 20 | 10 | 20 |
| max_features | 1.0 | 0.5 | 0.7 |
| max_samples | 0.2 | 0.1 | 0.1 |

| Candidate | Mean WAPE (%) | Population SD (pp) | Sample SD (pp) | Mean fit time (s) | Rank |
|---|---:|---:|---:|---:|---:|
| RF1 | 14.533614 | 1.400402 | 1.715135 | 2667.121463 | 1 |
| RF2 | 14.546318 | 1.469286 | 1.799500 | 551.506875 | 2 |
| RF3 | 14.620069 | 1.454165 | 1.780981 | 1119.366120 | 3 |

Total search time: 13,018.2784 seconds (3 h 36 min 58 s). RF1 achieved the best mean WAPE and lowest variability among the tested candidates. Its relative error reduction versus the original RF was approximately 1.00%. RF2 was only 0.012704 percentage points worse than RF1 while reducing mean fit time by 79.32%. RF2 is therefore the provisional efficiency-oriented candidate; RF1 remains the accuracy-oriented candidate. RF3 is dominated by RF2 on mean WAPE and fit time.

RandomizedSearchCV reports population standard deviation (ddof=0), whereas the original backtesting summary uses sample standard deviation (ddof=1). For three folds, multiply the population SD by sqrt(3/2). RF1 therefore has a sample SD of approximately 1.7151 pp, about 5.89% below the original RF, conditional on equivalent experimental settings.

## XGBoost search
| Parameter | XGB1 | XGB2 |
|---|---:|---:|
| colsample_bytree | 0.8 | 0.8 |
| learning_rate | 0.03 | 0.1 |
| max_depth | 5 | 3 |
| min_child_weight | 10 | 20 |
| n_estimators | 150 | 150 |
| reg_lambda | 5 | 10 |
| subsample | 1.0 | 0.8 |

| Candidate | Mean WAPE (%) | Fold elapsed times (min, rounded logs) |
|---|---:|---|
| XGB1 | 15.905890 | 2.2, 1.3, 1.0 |
| XGB2 | Not reported | 1.2, 1.8, 2.1 |

Total search time: 584.6734 seconds (9 min 45 s). XGB1 was the best candidate within the search, but its WAPE was 0.176790 pp higher than the original XGBoost (approximately 1.12% relative deterioration). It still outperformed Seasonal Naive on mean WAPE. The original XGBoost remains the provisional XGBoost candidate. The second candidate's exact score, both candidates' fold-level scores, standard deviations and mean fit times were not provided. Rounded CV log times include scoring and are not exact fit times.

## Consolidated comparison
| Configuration | Mean WAPE (%) | Relative gain vs. Seasonal Naive (%) |
|---|---:|---:|
| RF1 | 14.533614 | 10.0448 |
| RF2 | 14.546318 | 9.9662 |
| RF3 | 14.620069 | 9.5097 |
| Random Forest original | 14.680700 | 9.1344 |
| XGBoost original | 15.729100 | 2.6454 |
| XGB1 | 15.905890 | 1.5511 |
| Seasonal Naive | 16.156500 | 0.0000 |
| Linear History | 19.602700 | -21.3301 |

Combined search time: 13,602.9518 seconds (approximately 3 h 46 min 43 s). Search durations are not directly comparable to single-configuration training times.

## Selection and business implications
The lowest validation error does not automatically justify the highest computational cost. RF2 offers nearly the same accuracy as RF1 with substantially faster training. The original XGBoost remains a competitive alternative when frequent retraining is required. A provisional tolerance of 0.1 percentage points from the best RF WAPE can be used to select the fastest eligible RF candidate; this is an experimental decision, not a business-validated threshold.

## Limitations
- Only five candidate configurations and three temporal windows were evaluated. All sampled RF candidates had max_depth=16, limiting conclusions about depth.
- Hyperparameter selection on the same folds can produce optimistic validation estimates.
- Comparisons with the original models are conditional on equivalent feature availability, preprocessing, forecast origins and validation records; these were not independently audited.
- Tuned pooled WAPE, fold-level scores, worst-case WAPE and bias remain unreported. XGB2's exact score and XGBoost tuning variability are also unavailable.
- The final independent holdout has not been evaluated. No production superiority is established.

## Artifacts
- notebooks/11_hyperparameter_tuning.ipynb
- reports/hyperparameter_search_results.csv
- reports/hyperparameter_best_params.json

These are the planned experiment artifacts; their local contents were not inspected. The JSON best parameters should distinguish the search winner from any efficiency-oriented deployment candidate.

## Next steps
Export the complete cv_results_ tables, standardize the dispersion calculation, and compare fold-level errors and pooled WAPE where predictions are available. Continue error diagnostics, freeze the selection criteria and chosen configuration before evaluating the reserved holdout at the designated final evaluation stage. Preserve the original schedule.

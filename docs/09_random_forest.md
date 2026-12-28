# Random Forest Regressor

## 1. Objective

Develop a tree-based ensemble model for sales forecasting and evaluate its ability to capture nonlinear relationships and interactions between predictive features.

The experiment also investigates model generalization, forecasting stability, and potential improvements over traditional baselines and linear regression models.

## 2. Algorithm Overview

Random Forest combines multiple decision trees trained on bootstrap samples. The final regression prediction is obtained by averaging the individual tree predictions.

Random feature selection reduces correlation between trees and helps improve generalization.

Unlike linear regression, Random Forest can capture nonlinear relationships and complex feature interactions without explicitly defining mathematical transformations.

## 3. Experimental Methodology

The experiment is designed to preserve the feature set, temporal validation strategy, forecast horizon, and evaluation metrics used in previous forecasting experiments.

The forecasting methodology considers:

- Chronological training and validation splits.
- A fixed forecasting horizon of 15 days.
- Historical sales features available at prediction time.
- Preprocessing fitted exclusively on training data.
- Evaluation using MAE, RMSE, WAPE, and R².
- Comparison against traditional baselines and linear regression models.

The final holdout dataset remains reserved for final evaluation.

The equivalence of validation records and forecasting conditions across experiments must be confirmed before drawing definitive comparative conclusions.

## 4. Hyperparameter Configuration

| Parameter | Initial value |
|---|---:|
| n_estimators | 30 |
| max_depth | 12 |
| min_samples_leaf | 20 |
| max_features | 0.7 |
| max_samples | 0.2 |
| bootstrap | True |
| random_state | 42 |
| n_jobs | 2 |

The initial configuration prioritizes computational efficiency and controlled model complexity.

### Hyperparameter Rationale

- **n_estimators:** Controls the number of decision trees in the ensemble.
- **max_depth:** Limits tree complexity and helps reduce overfitting.
- **min_samples_leaf:** Prevents excessively specific leaf predictions.
- **max_features:** Introduces feature-level randomness.
- **max_samples:** Reduces computational requirements through bootstrap subsampling.
- **bootstrap:** Enables sampling with replacement.
- **random_state:** Supports experimental reproducibility.
- **n_jobs:** Controls parallel processing.

The values above represent the initial proposed configuration.

## 5. Model Evaluation

The Random Forest model achieved the following reported validation results:

| Metric | Result |
|---|---:|
| MAE | 75.5952 |
| RMSE | 251.4113 |
| WAPE (%) | 16.0983 |
| R² | 0.9614 |
| Training time | 252.3944 |

### Evaluation Interpretation

The model achieved a WAPE of approximately 16.10%, meaning that the accumulated absolute forecasting error corresponds to approximately 16.10% of the observed sales volume.

The R² score of 0.9614 indicates that the model accounts for a substantial proportion of the observed target variance relative to a constant mean prediction on the validation dataset.

However, a high R² does not necessarily indicate superior forecasting performance compared with traditional baselines.

## 6. Generalization Analysis

### 6.1. Overfitting Investigation

Training sample and validation metrics were compared to investigate potential overfitting.

| Dataset | MAE | RMSE | WAPE (%) | R² |
|---|---:|---:|---:|---:|
| Training Sample | 83.1650 | 328.3284 | 23.8144 | 0.9064 |
| Validation | 75.5952 | 251.4113 | 16.0983 | 0.9614 |

### 6.2. Relative Performance Variation

| Metric | Relative variation |
|---|---:|
| MAE | -9.10% |
| RMSE | -23.43% |
| WAPE | -32.40% |
| R² | +6.07% |

The validation dataset presented better performance across all evaluated metrics.

No classical evidence of overfitting was observed in this comparison.

### 6.3. Potential Explanations

The improved validation performance may be associated with:

- Differences in temporal sales distributions.
- Higher historical sales volatility.
- Differences between the training sample and validation population.
- Greater concentration of extreme observations in the training sample.
- More predictable seasonal patterns during validation.

These explanations remain hypotheses and require additional investigation.

### 6.4. Generalization Limitations

The absence of a classical overfitting pattern does not guarantee model generalization.

Additional temporal backtesting, feature availability verification, and data leakage checks are required to evaluate performance consistency across different forecasting periods.

## 7. Feature Importance

Random Forest provides impurity-based feature importance scores that estimate the relative contribution of features to reductions in tree impurity.

The analysis focuses on:

- Historical sales features.
- Lag variables.
- Rolling statistics.
- Calendar variables.
- Store identifiers.
- Product family identifiers.
- Promotional information, when available at prediction time.

### Feature Importance Results

| Rank | Feature | Importance |
|---:|---|---:|
| 1 | numerical__sales_lag_28 | 0.827695 |
| 2 | categorical__family_GROCERY I | 0.095199 |
| 3 | numerical__onpromotion | 0.038438 |
| 4 | categorical__family_BEVERAGES | 0.008473 |
| 5 | categorical__month_1 | 0.005483 |

### Interpretation Limitations

Impurity-based feature importance may favor high-cardinality variables and distribute importance across correlated features.

Feature importance does not establish causality.

Permutation importance may be investigated in future experiments to complement this analysis.

## 8. Business Performance Analysis

Forecasting performance is evaluated by date and product family to identify segments with high relative and absolute forecasting errors.

### 8.1. Product Family Evaluation

The following indicators are considered:

- Total observed sales.
- Total predicted sales.
- Accumulated absolute error.
- Mean absolute error.
- WAPE.
- Number of evaluated observations.

WAPE is treated as undefined for product families with zero total observed sales.

### 8.2. Commercial Intelligence Analysis

| Indicator | Product Family | Result | Unit |
|---|---|---|---:|
| Highest WAPE | BOOKS | 16287.46 | % |
| Highest accumulated absolute error | BEVERAGES | 447640.922318 | Sales |
| Highest sales volume | GROCERY I | 3648989.508 | Sales |

### 8.3. Business Interpretation

The product family with the highest WAPE is not necessarily the family with the highest accumulated absolute error or sales volume.

These indicators represent different business perspectives:

- **WAPE:** Relative forecasting difficulty.
- **Absolute error:** Accumulated forecasting discrepancy.
- **Sales volume:** Operational representativeness.

Forecasting improvements should consider both relative accuracy and operational impact.

Additional financial information would be required to quantify the monetary impact of forecasting errors.

## 9. Model Comparison

### 9.1. Experimental Results

| Model | MAE | RMSE | WAPE (%) | Gain vs. Baseline (%) |
|---|---:|---:|---:|---:|
| Seasonal Naive | 67.2037 | 271.9590 | 14.3113 | 0.00 |
| Random Forest | 75.5952 | 251.4113 | 16.0983 | -12.49 |
| Linear History | 81.1826 | 238.2340 | 17.2882 | -20.80 |
| Moving Average 7 | 98.9536 | 351.8940 | 21.0726 | -47.24 |
| Naive | 196.0780 | 677.8430 | 41.7556 | -191.77 |
| Linear Calendar | 274.8600 | 710.9610 | 58.5325 | -309.00 |

Relative gain is measured against the Seasonal Naive WAPE. Negative values indicate deterioration compared with the reference baseline.

The comparison remains conditional on equivalent validation records, forecasting horizons, and feature availability.

### 9.2. Random Forest vs. Linear History

| Metric | Linear History | Random Forest | Relative variation |
|---|---:|---:|---:|
| MAE | 81.1826 | 75.5952 | -6.88% |
| RMSE | 238.2340 | 251.4113 | +5.53% |
| WAPE (%) | 17.2882 | 16.0983 | -6.88% |

Random Forest achieved lower MAE and WAPE than the historical linear regression model.

However, Linear History maintained a lower RMSE, indicating better performance under a metric that penalizes large forecasting errors more heavily.

Residual-level analysis is required to understand the distribution of these errors.

### 9.3. Random Forest vs. Seasonal Naive

| Metric | Seasonal Naive | Random Forest | Relative variation |
|---|---:|---:|---:|
| MAE | 67.2037 | 75.5952 | +12.49% |
| RMSE | 271.9590 | 251.4113 | -7.56% |
| WAPE (%) | 14.3113 | 16.0983 | +12.49% |

Random Forest improved RMSE compared with Seasonal Naive but did not outperform the baseline in MAE or WAPE.

Seasonal Naive remains the leading reference model according to the reported WAPE results.

### 9.4. Current Model Ranking

Based on the reported WAPE values:

1. Seasonal Naive
2. Random Forest
3. Linear History
4. Moving Average 7
5. Naive
6. Linear Calendar

These results demonstrate that increased algorithmic complexity does not necessarily produce superior forecasting accuracy.

## 10. Limitations

The main limitations identified in this experiment include:

- Computational and memory requirements.
- Limited extrapolation capabilities.
- Reduced interpretability compared with linear regression.
- Potential bias in impurity-based feature importance.
- Sensitivity to hyperparameter configuration.
- Potential differences between training and validation distributions.
- Limited evidence of temporal performance stability.
- Unconfirmed equivalence of evaluation conditions across all experiments.
- Lack of financial information for monetary impact assessment.

The reported results should not be interpreted as definitive evidence of future forecasting performance.

## 11. Key Findings

- Random Forest achieved a validation WAPE of 16.0983%.
- The validation R² score reached 0.9614.
- Random Forest reduced WAPE by approximately 6.88% compared with Linear History.
- Random Forest reduced RMSE by approximately 7.56% compared with Seasonal Naive.
- Seasonal Naive maintained the lowest reported MAE and WAPE.
- Linear History maintained the lowest reported RMSE.
- No classical evidence of overfitting was observed in the training sample and validation comparison.
- Additional temporal validation is necessary to assess model stability.
- Model selection should consider forecasting accuracy, computational complexity, interpretability, and operational requirements.

## 12. Experimental Artifacts

The Random Forest experiment uses the previous model results stored in:

`reports/linear_regression_results.csv`

The following files are designated for the Random Forest experiment:

| File | Description |
|---|---|
| `random_forest_results.csv` | Consolidated model comparison |
| `random_forest_family_performance.csv` | Product family forecasting metrics |
| `random_forest_commercial_analysis.csv` | Commercial intelligence indicators |
| `random_forest_importance.csv` | Feature importance scores |
| `random_forest_predictions.csv` | Individual forecasting predictions |
| `random_forest_generalization.csv` | Training and validation metrics |

These artifacts support experimental reproducibility and preserve the results of previous forecasting experiments.

File availability depends on the successful execution of the corresponding export procedures.

## 13. Next Steps

- Complete the feature importance analysis.
- Complete the product family performance analysis.
- Record model training time.
- Investigate XGBoost as an alternative ensemble method.
- Compare all models under equivalent temporal validation conditions.
- Implement walk-forward validation and temporal backtesting.
- Investigate hyperparameter optimization.
- Evaluate forecasting stability across multiple periods.
- Preserve the final holdout for independent evaluation.
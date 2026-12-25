# Linear Regression

## Objective
Develop and evaluate a linear regression model for sales forecasting against traditional baselines.

## Model overview
Simple and multiple linear regression; Ordinary Least Squares minimizes squared residuals. Consider linearity, error dependence, heteroscedasticity and multicollinearity.

## Methodology
Use the same temporal validation dates and forecast horizon as the baselines. Preserve the final holdout. Select only features available at prediction time, including calendar variables, store, family, lag 28 and promotions if known in advance. Fit median imputation and categorical One-Hot Encoding on training data only, using a scikit-learn pipeline with LinearRegression.

## Evaluation
| Metric | Result |
|---|---|
| MAE | 81.1826 |
| RMSE | 238.2340 |
| WAPE (%) | 17.2882 |

## Analysis
Compare raw and zero-clipped predictions. Inspect residual distribution, residuals versus predictions, coefficients and daily sales. Coefficient magnitude depends on feature scale. Compare against Naive, Seasonal Naive and Moving Average using identical evaluation records.

## Findings and limitations
Insert actual experimental results. Discuss nonlinear relationships, negative predictions and residual patterns. Next step: Random Forest.

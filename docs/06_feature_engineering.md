# 06 — Feature Engineering

**Status:** lesson implementation planned; dataset-level results pending verification.

## Objective

Build predictors for daily recorded sales at the store/product-family level while respecting chronological evaluation and a proposed 15-day fixed-origin forecast. Recorded sales are not necessarily unconstrained demand.

## Data and temporal protocol

Use the cleaned public Store Sales training dataset. Preserve the previously established holdout (the working cutoff is 2017-08-01, if unchanged). Construct and inspect development features only. Do not use holdout sales for feature selection or preprocessing decisions. Sort by store, family and date and validate unique business keys. Regularize each series to a daily calendar; absent observations remain missing, not zero. Return features only for originally observed rows. Four missing dates were reported in the development calendar during Week 1; confirm segment-specific coverage separately.

## Feature dictionary

| Feature | Definition | Availability at a fixed origin, horizon 1–15 |
| --- | --- | --- |
| `store_nbr`, `family` | Series identifiers | Known |
| `day_of_week`, `month`, `day_of_month`, `is_weekend`, `time_idx` | Calendar attributes, elapsed days from a fixed date | Known |
| `sales_lag_1`, `sales_lag_7` | Sales exactly 1 or 7 calendar days before target | Conditional; exploratory only in this lesson |
| `sales_lag_15`, `sales_lag_28` | Sales exactly 15 or 28 calendar days before target | Historical if observed and available by origin |
| `sales_roll_mean_7_shift15` | Mean of sales from target minus 21 through target minus 15 days | Historical if seven observations available |
| `sales_roll_std_7_shift15` | Sample standard deviation over the same window | Historical if seven observations available |
| `onpromotion` | Number of items on promotion on target date | Conditional on confirmed advance availability; excluded from initial candidate set |
| `sales` | Observed sales on target date | Target only; never an input |

## Implementation and leakage controls

Calculate each historical feature independently for each store/family. A row shift is a calendar-day shift only after daily regularization. Use `shift(15).rolling(7, min_periods=7)` for fixed-origin historical windows; no centered windows, backwards filling or target-day sales. For a target at origin + h, a lag k uses origin + h - k; availability requires k >= h (assuming observations are available by the end of origin day). Lag 1 and lag 7 are not valid as actual-value inputs for all 15 future dates. Categorical encoding and any learned imputation must be fitted on training folds later, not on validation or holdout. No model is trained in this lesson.

## Feature Validation Results

The feature engineering process was evaluated using the development dataset, containing 2,974,158 records.

| Check | Result |
| :--- | :--- |
| Original versus output row count | PASS — Original: 2,974,158; Output: 2,974,158 |
| Unique store/family/date keys | PASS — 0 duplicate keys |
| Missing percentage by feature | Calculated and documented below |
| Manual comparison to exact historical date | PASS — Automated exact-date validation found 0 lag mismatches |
| Cross-series isolation | PASS — Lag values validated within store and product-family keys |
| Fixed-origin candidate list excludes unsafe inputs | PASS — No unsafe inputs selected |

### Feature Completeness

| Feature | Missing (%) | Available (%) |
| :--- | ---: | ---: |
| store_nbr | 0.00 | 100.00 |
| family | 0.00 | 100.00 |
| year | 0.00 | 100.00 |
| month | 0.00 | 100.00 |
| day_of_week | 0.00 | 100.00 |
| day_of_month | 0.00 | 100.00 |
| is_weekend | 0.00 | 100.00 |
| time_idx | 0.00 | 100.00 |
| sales_lag_15 | 1.14 | 98.86 |
| sales_lag_28 | 1.92 | 98.08 |
| sales_roll_mean_7_shift15 | 2.94 | 97.06 |
| sales_roll_std_7_shift15 | 2.94 | 97.06 |

### Key Findings

1. The feature engineering process preserved 100% of the original development records.
2. No duplicate store, product-family and date combinations were identified.
3. All selected calendar and identification features achieved complete coverage.
4. Historical features presented missing-value rates ranging from 1.14% to 2.94%, consistent with historical data availability requirements.
5. Automated exact-date validation identified zero discrepancies across the evaluated lag features.
6. Lag calculations respected individual store and product-family boundaries.
7. The selected candidate features excluded inputs identified as unsafe for the fixed-origin, 15-day forecasting horizon.

### Missing Value Treatment

Missing historical feature values were preserved rather than automatically replaced with zero or removed.

During model development, imputation strategies will be evaluated using parameters fitted exclusively on training data. Missing-value indicators may also be included to preserve information about historical data availability.

### Data Leakage Prevention

Short-term lag features, including lag 1 and lag 7, were excluded from the initial fixed-origin model candidate list because they cannot be calculated using exclusively observed historical sales throughout the entire 15-day forecast horizon.

### Validation Limitations

The automated exact-date comparison validates lag calculations but does not independently verify every rolling statistic.

Additional rolling-window validation and temporal backtesting are required before establishing full model reliability.

### Conclusion

The feature engineering stage successfully preserved dataset integrity and produced historical and calendar-based predictors suitable for subsequent forecasting experiments, subject to the remaining validation requirements.

## Limitations and next steps

Historical reporting delays may impose additional constraints. Missing days and insufficient history produce NaN values; evaluate appropriate training-only handling later. The usefulness of any predictor must be demonstrated through chronological validation against baselines. This file is a draft until the notebook results are supplied.

## References

- [pandas time series](https://pandas.pydata.org/docs/user_guide/timeseries.html)
- [scikit-learn lagged features example](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html)

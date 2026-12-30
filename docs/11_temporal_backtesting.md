## Temporal Backtesting Results

### Experimental Setup

Four forecasting approaches were evaluated across three chronological validation windows using an expanding-window strategy and a fixed 15-day forecasting horizon.

The evaluated approaches were Seasonal Naive, Linear History, Random Forest, and XGBoost.

The final holdout period was reserved for independent evaluation.

### Performance by Validation Fold

| Model | Fold 1 WAPE (%) | Fold 2 WAPE (%) | Fold 3 WAPE (%) |
|---|---:|---:|---:|
| Random Forest | 16.6694 | 13.0905 | 14.2823 |
| XGBoost | 17.3685 | 14.4392 | 15.3798 |
| Seasonal Naive | 16.4543 | 17.7040 | 14.3113 |
| Linear History | 22.6562 | 17.6400 | 18.5119 |

### Consolidated Performance

| Model | Mean WAPE (%) | WAPE Std. Dev. | Worst WAPE (%) | Pooled WAPE (%) | Gain vs. Baseline (%) |
|---|---:|---:|---:|---:|---:|
| Random Forest | 14.6807 | 1.8224 | 16.6694 | 14.6565 | 9.1344 |
| XGBoost | 15.7291 | 1.4956 | 17.3685 | 15.7095 | 2.6453 |
| Seasonal Naive | 16.1565 | 1.7159 | 17.7040 | 16.1854 | 0.0000 |
| Linear History | 19.6027 | 2.6801 | 22.6562 | 19.5742 | -21.3299 |

### Computational Performance

| Model | Total Training Time (s) | Average Training Time per Fold (s) |
|---|---:|---:|
| Random Forest | 2312.4572 | 770.8191 |
| XGBoost | 301.7895 | 100.5965 |
| Linear History | 65.5016 | 21.8339 |
| Seasonal Naive | 0.0000 | Not applicable |

XGBoost required approximately 86.95% less training time than Random Forest.

### Baseline Comparison

| Model | Validation Folds | Baseline Wins | Win Rate (%) |
|---|---:|---:|---:|
| Random Forest | 3 | 2 | 66.67 |
| XGBoost | 3 | 1 | 33.33 |
| Linear History | 3 | 1 | 33.33 |

### Key Findings

- Random Forest achieved the lowest mean WAPE, pooled WAPE, and worst-case WAPE among the evaluated approaches.
- Random Forest reduced mean WAPE by 9.13% compared with Seasonal Naive.
- XGBoost reduced mean WAPE by 2.65% compared with Seasonal Naive.
- XGBoost demonstrated the lowest observed variability across validation windows.
- Random Forest outperformed Seasonal Naive in two of the three validation folds.
- A substantial portion of the Random Forest improvement was concentrated in the second validation window.
- XGBoost provided a favorable trade-off between forecasting performance and computational cost.
- Model rankings differed from the initial single-window experiments, highlighting the importance of temporal backtesting.

### Limitations

- Only three validation windows were evaluated.
- Observed temporal stability does not guarantee future forecasting performance.
- Differences in feature sets, preprocessing, and model configurations between initial experiments and backtesting must be investigated.
- Hyperparameters have not yet been systematically optimized.
- The final holdout evaluation remains pending.
- Training times exclude some prediction, evaluation, and data-processing operations.

### Next Steps

Random Forest and XGBoost will be prioritized for hyperparameter optimization.

The current backtesting results will serve as experimental references. Optimized configurations must be evaluated using equivalent temporal windows, feature availability, preprocessing, and scoring procedures.

Final model selection will consider forecasting accuracy, temporal stability, computational efficiency, and independent holdout performance.
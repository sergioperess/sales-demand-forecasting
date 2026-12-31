# Sales Forecasting & Demand Intelligence

## 1. Project Overview

This project aims to develop a Machine Learning solution for retail sales forecasting, combining data analysis, statistical methods, time series forecasting, and business intelligence.

The project is part of a broader initiative called **Sales Intelligence Platform**, designed to integrate predictive analytics, artificial intelligence, commercial performance analysis, and data engineering.

## 2. Business Problem

Accurate sales forecasting is essential for retail companies to improve inventory management, commercial planning, product availability, and operational efficiency.

Inaccurate forecasts may lead to:

- Excess inventory;
- Product shortages;
- Lost sales opportunities;
- Increased operational costs;
- Inefficient promotional planning;
- Poor resource allocation.

This project investigates how historical sales data and relevant explanatory variables can be used to predict future sales and support data-driven business decisions.

## 3. Project Objectives

### Main Objective

Develop and evaluate Machine Learning models capable of forecasting future retail sales at the store and product family level.

### Specific Objectives

- Understand historical sales behavior.
- Assess data quality and consistency.
- Identify trends, seasonality, and sales patterns.
- Investigate the relationship between promotional activity and sales.
- Develop relevant predictive features.
- Implement baseline forecasting models.
- Train and compare Machine Learning algorithms.
- Evaluate model performance using temporal validation.
- Develop an interactive dashboard for forecast visualization.
- Document technical decisions and business insights.

## 4. Dataset

The project uses the publicly available **Store Sales — Time Series Forecasting** dataset provided by Kaggle.

Dataset source:

https://www.kaggle.com/competitions/store-sales-time-series-forecasting

The dataset contains historical sales information from Corporación Favorita, an Ecuadorian grocery retailer.

### Available Data Files

| File | Description |
|---|---|
| train.csv | Historical sales and promotional information |
| test.csv | Future observations for forecasting |
| stores.csv | Store characteristics and locations |
| oil.csv | Historical oil prices |
| holidays_events.csv | Holidays and relevant events |
| transactions.csv | Daily store transactions |
| sample_submission.csv | Expected competition submission format |

### Main Variables

| Variable | Description | Role |
|---|---|---|
| id | Unique record identifier | Identifier |
| date | Observation date | Temporal variable |
| store_nbr | Store identifier | Categorical feature |
| family | Product family | Categorical feature |
| sales | Observed sales | Target variable |
| onpromotion | Number of promoted items | Potential predictive feature |

### Data Granularity

Each observation represents a combination of:

- Date;
- Store;
- Product family.

The target variable is `sales`.

Observed sales should not be interpreted as financial revenue or unconstrained customer demand.

## 5. Technologies

### Currently Used

- Python
- Pandas
- NumPy
- Matplotlib
- Jupyter Notebook
- Git
- GitHub

### Planned Technologies

- Scikit-learn
- XGBoost
- Plotly
- Streamlit
- Docker
- SQL

## 6. Project Structure

```text
sales-demand-forecasting/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_cleaning.ipynb
│   └── 03_time_series_analysis.ipynb  # in development
│
├── src/
├── models/
├── reports/
│
├── README.md
├── requirements.txt
└── .gitignore
```

The project structure separates raw data, processed data, exploratory notebooks, reusable source code, trained models, and analytical reports.

## 7. Methodology

The project follows an iterative Machine Learning development process:

1. Business problem definition.
2. Data collection and understanding.
3. Exploratory Data Analysis.
4. Data cleaning and preprocessing.
5. Feature engineering.
6. Baseline model development.
7. Machine Learning model training.
8. Temporal validation.
9. Model evaluation and comparison.
10. Dashboard development.
11. Documentation and deployment.

### Temporal Validation Strategy

Since this project involves time series forecasting, chronological data splitting will be used instead of random splitting.

A final historical holdout period will be reserved for model evaluation.

Exploratory decisions, feature selection, preprocessing strategies, and model optimization should not use information from the reserved evaluation period.

This approach reduces the risk of data leakage and provides a more realistic assessment of forecasting performance.

## 8. Exploratory Data Analysis

### 8.1. Initial Data Understanding

The initial exploration focused on understanding:

- Dataset dimensions;
- Variable types;
- Historical date ranges;
- Number of stores;
- Number of product families;
- Target variable characteristics;
- Data granularity;
- Potential data quality issues.

The original training dataset contains approximately three million observations, providing a substantial historical foundation for sales forecasting.

### 8.2. Data Quality Assessment

A data quality assessment was conducted to investigate the following dimensions:

| Dimension | Validation |
|---|---|
| Completeness | Missing values |
| Uniqueness | Duplicate business keys |
| Validity | Negative sales and promotional values |
| Consistency | Potential business rule violations |
| Granularity | Date, store, and product family combinations |

The assessment also included the identification of observations with zero sales.

Zero sales should not automatically be interpreted as missing data, as they may represent legitimate commercial behavior, product unavailability, or intermittent demand.

Data quality issues were investigated before defining corrective preprocessing strategies.

### 8.3. Descriptive Statistics

Descriptive statistics were calculated to understand the central tendency, variability, and distribution of the target variable.

The analysis included:

- Mean;
- Median;
- Standard deviation;
- Minimum and maximum values;
- Quartiles;
- Interquartile range;
- Skewness;
- Zero-sales frequency.

The initial descriptive analysis of the original dataset presented the following approximate results:

| Statistic | Value |
|---|---:|
| Number of observations | 3,000,888 |
| Mean | 357.78 |
| Median | 11.00 |
| Standard deviation | 1,102.00 |
| Minimum | 0.00 |
| First quartile | 0.00 |

The substantial difference between the mean and median suggests a strongly positively skewed sales distribution.

These initial statistics refer to the original dataset. Development-set statistics should be calculated separately.

### 8.4. Sales Distribution

Histograms were developed to investigate the distribution of the target variable.

The original histogram revealed:

- A substantial concentration of observations within the lowest sales ranges;
- A long right tail;
- Extreme sales values exceeding 120,000;
- Significant differences in sales magnitude.

The presence of extreme values makes it difficult to visualize smaller sales volumes using a conventional histogram.

These characteristics suggest that a single measure of central tendency may not adequately represent the overall sales distribution.

### 8.5. Logarithmic Transformation

A logarithmic transformation was explored using:

```python
sales_log = np.log1p(sales)
```

The purpose of this transformation is to compress large values while preserving zero-sales observations.

The original and transformed distributions were investigated to assess potential differences in skewness and interpretability.

A logarithmic target transformation may be evaluated during future model development.

However, its adoption will depend on forecasting performance rather than visual symmetry alone.

### 8.6. Outlier Analysis

Potential outliers were investigated using the Interquartile Range (IQR) method.

The upper threshold was calculated using:

```python
iqr = q3 - q1
upper_bound = q3 + 1.5 * iqr
```

Observations exceeding this threshold were flagged for further investigation.

Potential explanations for extreme sales values include:

- Promotional campaigns;
- Seasonal demand;
- Holidays;
- Differences between stores;
- High-volume product families;
- Potential data quality issues.

A global outlier threshold may classify legitimate observations from high-volume product families as unusual.

Therefore, additional segment-level analysis is necessary before defining outlier treatment strategies.

Extreme observations should not be automatically removed, as they may represent commercially relevant demand peaks.

### 8.7. Product Family Analysis

Sales were aggregated by product family to investigate differences in commercial performance.

The analysis included:

- Total sales by product family;
- Average sales;
- Median sales;
- Sales variability;
- Zero-sales frequency;
- Distribution comparisons using boxplots.

Differences in sales magnitude and variability between product families may influence model training and evaluation.

Additional care is required when comparing product families that use different sales units.

### 8.8. Store Performance Analysis

Historical sales were aggregated by store to identify differences in recorded sales volumes.

Potential explanatory factors include:

- Store size;
- Geographic location;
- Customer characteristics;
- Product availability;
- Local commercial conditions.

Future analysis will incorporate store characteristics from `stores.csv` to investigate these hypotheses.

### 8.9. Promotional Activity Analysis

Sales observations with and without promotional activity were compared.

A boolean variable was created to identify promotional observations:

```python
df_dev["has_promotion"] = df_dev["onpromotion"] > 0
```

The analysis investigates whether promotional activity is associated with differences in sales performance.

However, statistical association does not establish causality.

Other factors, such as seasonality, holidays, store characteristics, and product availability, may influence the observed relationship.

Promotional information represents a potential predictive feature, provided that it is available at the time of forecasting.

### 8.10. Sales Evolution

Daily sales were aggregated to investigate historical commercial behavior.

Time series visualization provides an initial foundation for identifying:

- Long-term trends;
- Seasonal patterns;
- Demand fluctuations;
- Unusual sales peaks;
- Potential changes in commercial behavior.

Further temporal analysis will be conducted during the next development stages.

## 9. Data Cleaning and Quality Validation

### 9.1. Validation Methodology

The data preparation stage evaluated completeness, uniqueness, validity, and consistency using Pandas. The expected business key is the combination of `date`, `store_nbr`, and `family`.

The assessment compared quality indicators before and after cleaning to verify that the process preserved historical sales information.

### 9.2. Data Quality Summary

| Quality metric | Before cleaning | After cleaning | Difference |
|---|---:|---:|---:|
| Total records | 3,000,888 | 3,000,888 | 0 |
| Missing values | 0 | 0 | 0 |
| Exact duplicate records | 0 | 0 | 0 |
| Duplicate business keys | 0 | 0 | 0 |
| Negative sales | 0 | 0 | 0 |
| Negative promotions | 0 | 0 | 0 |
| Invalid dates | 0 | 0 | 0 |
| Invalid store identifiers | 0 | 0 | 0 |
| Empty product families | 0 | 0 | 0 |
| Zero sales records | 939,130 | 939,130 | 0 |
| Total sales volume | 1,073,644,952.20 | 1,073,644,952.20 | 0.00 |

### 9.3. Cleaning Decisions and Findings

- All 3,000,888 records were preserved.
- No inconsistencies were identified by the reported integrity checks; no imputation or record removal was required for those conditions.
- The business key was unique across the evaluated dataset.
- Zero-sales observations account for approximately 31.30% of all records and were preserved as observed outcomes, not treated as missing values.
- The aggregate historical sales volume remained unchanged. This measure is not financial revenue and may combine different sales units.

Potential explanations for zero sales include intermittent demand, inventory unavailability, and store operating conditions. These hypotheses require further investigation.

### 9.4. Outlier and Promotional Analysis

The proposed analysis compares global IQR thresholds with product-family-specific thresholds. Family thresholds are joined to sales records using a many-to-one merge on `family`. Potential outliers are flagged using the lower and upper bounds Q1 - 1.5 × IQR and Q3 + 1.5 × IQR.

Families with zero IQR require special attention because sparse sales distributions can cause legitimate positive observations to be flagged. Outliers should not be automatically removed without evidence of data errors.

Promotional analysis compares outlier frequencies for observations with and without promotions. Association does not establish causality.

Quantitative results for the IQR comparison, promotional analysis, and zero-IQR families are pending confirmation.

### 9.5. Data Leakage Prevention and Preservation

Full-history statistical thresholds are exploratory only. Any preprocessing parameters used for modeling must be fitted on training data and applied to validation and test data without refitting. Target-derived indicators must not be used as predictors when unavailable at forecast time.

The raw dataset must remain unchanged. The intended processed output is `data/processed/train_clean.csv`; the final validation and export where applicable were reported complete; the exact output file has not been independently verified. Raw and processed data should remain excluded from Git version control.

## 10. Time Series Analysis

### 10.1. Objective and Temporal Data Validation

This stage investigates trends, seasonality, temporal dependence, and differences between store-product-family series. Analyses are designed to use the development period (`df_dev`), preserving the final chronological holdout. If no cutoff has already been established, the proposed holdout is the last 15 calendar days.

Calendar coverage is checked using a daily date range and the observed dates. Missing dates are distinguished from recorded zero sales; neither is automatically imputed. Daily record counts are examined to identify changes in coverage.

### 10.2. Daily Sales Evolution and Moving Averages

Daily recorded sales are aggregated using `groupby`, `sum(min_count=1)`, and `asfreq("D")`. The aggregate may combine different sales units and should not be interpreted as revenue.

Trailing moving averages with 7- and 28-day windows are used to investigate short-term fluctuations and longer-term trends. Complete windows are required; missing dates are investigated rather than filled solely for visualization.

### 10.3. Weekly and Monthly Seasonality

Weekly analysis compares mean, median, standard deviation, and observed day counts by weekday. Monthly analysis compares total sales, average daily sales, and observed days by year and month. Recurring patterns should be distinguished from long-term growth and incomplete months.

### 10.4. Store and Product Family Analysis

Store 1 and the product families `GROCERY I` and `BEAUTY` are the selected illustrative segments. The comparison uses daily series, 28-day moving averages, weekday profiles normalized by each family's mean weekday value, zero-sales frequency, and relative variability.

Zero-sales frequency uses observed days as its denominator, excluding missing observations. The coefficient of variation (standard deviation divided by mean, multiplied by 100) supports comparisons across different scales, but is unstable when the mean is near zero.

### 10.5. Autocorrelation

Autocorrelation is evaluated for lags 1 through 28 on aggregate daily sales and the selected `GROCERY I` segment. Peaks at multiples of seven relative to neighboring lags may suggest weekly seasonality. Persistent high correlations may also reflect trend; autocorrelation alone does not establish predictability.

### 10.6. Data Leakage Prevention

Descriptive moving averages may include the current observation. Predictive features for one-step-ahead forecasting must exclude the target day's sales:

```python
# Descriptive analysis
sales.rolling(7).mean()

# One-step-ahead predictive feature
sales.shift(1).rolling(7).mean()
```

At store-family level, shifts and rolling calculations must be performed within each series. Multi-step forecasts must only use information available at the forecast origin.

### 10.7. Results Pending Confirmation

| Indicator | Result |
|---|---|
| Missing calendar dates | Pending |
| Long-term sales trend | Pending |
| Highest and lowest average sales weekdays | Pending |
| Recurring monthly patterns | Pending |
| Aggregate autocorrelation at lags 7 and 28 | Pending |
| Segment autocorrelation at lags 7 and 28 | Pending |
| Zero-sales frequency by selected family | Pending |
| Coefficient of variation by selected family | Pending |

The numerical outputs and plots have not yet been supplied for documentation. No empirical conclusions about temporal patterns are asserted at this stage.

### 10.8. Machine Learning Implications

Weekly seasonality, if confirmed, motivates a Seasonal Naive baseline and candidate weekly lag features. Trends motivate investigation of temporal predictors, while differences between segments motivate segment-level evaluation. Intermittent sales require careful baseline and metric selection. These are modeling hypotheses to be tested using temporal validation, not final model choices.

## 11. Key Findings

The exploratory analysis has provided the following preliminary insights:

1. The original sales distribution exhibits strong positive skewness.
2. Most observations are concentrated in the lower sales ranges.
3. Extreme sales values significantly affect conventional histogram visualization.
4. The first quartile is equal to zero, indicating a substantial presence of zero-sales observations.
5. The difference between the mean and median demonstrates that average sales alone may not adequately represent typical observations.
6. Outlier identification requires business context and should not automatically lead to data removal.
7. Promotional activity represents a relevant candidate for predictive feature development, although its causal effect has not been established.

8. All reported integrity checks returned zero inconsistencies, and all records and aggregate sales volume were preserved.
9. Zero-sales observations represent approximately 31.30% of the dataset.

These findings will guide future preprocessing, feature engineering, and model evaluation decisions.

## 12. Machine Learning Implications

The exploratory analysis identified several considerations for future model development.

| Observation | Potential Modeling Implication |
|---|---|
| Positive skewness | Evaluate target transformation |
| Zero-sales observations | Investigate intermittent demand |
| Extreme sales values | Assess sensitivity to squared-error loss |
| Differences between product families | Evaluate segment-level performance |
| Promotional activity | Investigate predictive features |
| Temporal dependencies | Develop lag and rolling features |
| Historical sales patterns | Investigate trends and seasonality |

All modeling decisions will be evaluated through appropriate temporal validation.

## 13. Planned Machine Learning Models

The following approaches are planned for implementation and comparison:

### Baseline Models

- Naive Forecast;
- Seasonal Naive Forecast;
- Moving Average Forecast.

### Machine Learning Models

- Linear Regression;
- Random Forest Regressor;
- XGBoost Regressor.

The objective is to compare model performance and understand the advantages, limitations, and appropriate use cases of each algorithm.

No final model has been selected at this stage.

## 14. Evaluation Metrics

The project will evaluate forecasting performance using:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| WAPE | Weighted Absolute Percentage Error |

These metrics will provide complementary perspectives on forecasting accuracy.

MAPE requires particular caution because the dataset contains zero-sales observations.

Model evaluation will also consider performance across different stores and product families.

## 15. Expected Deliverables

- Exploratory Data Analysis notebook;
- Data quality assessment;
- Preprocessing pipeline;
- Feature engineering pipeline;
- Baseline forecasting models;
- Trained Machine Learning models;
- Model comparison report;
- Interactive forecasting dashboard;
- Dockerized application;
- Technical documentation.

## 16. Development Progress

### Week 1 — Data Understanding and Exploration

#### Day 1 — December 14, 2026

- [x] Studied Machine Learning fundamentals.
- [x] Understood regression and classification.
- [x] Studied chronological data splitting.
- [x] Configured the Python virtual environment.
- [x] Created the project repository structure.
- [x] Downloaded and loaded the dataset.
- [x] Completed introductory Pandas exercises.
- [x] Defined the business problem.
- [x] Created the initial README.
- [x] Completed the initial Git commit.

#### Day 2 — December 15, 2026

- [x] Studied Exploratory Data Analysis fundamentals.
- [x] Studied mean, median, and standard deviation.
- [x] Studied quartiles, IQR, and outliers.
- [x] Investigated data quality.
- [x] Calculated and interpreted descriptive statistics.
- [x] Developed histograms and boxplots.
- [x] Analyzed sales by store and product family.
- [x] Investigated promotional activity and sales.
- [x] Documented preliminary findings.
- [x] Completed the second Git commit.

#### Day 3 — December 16, 2026 (Completed)

- [x] Studied data quality dimensions, missing-value treatment, and data leakage.
- [x] Audited the dataset and constructed the quality report.
- [x] Validated duplicates and business rules.
- [x] Investigated global and family-specific outliers.
- [x] Validated the final dataset and exported where applicable.
- [x] Updated documentation and completed the third Git commit.

Completion and 180 minutes of study were reported by the author. Detailed outlier and promotion results remain pending documentation.

#### Day 4 — December 17, 2026 (In Progress)

- [ ] Confirm temporal coverage and daily sales analysis.
- [ ] Confirm trend and weekly/monthly seasonality results.
- [ ] Confirm segment comparison and autocorrelation results.
- [x] Prepare time series analysis documentation structure.
- [ ] Record at least five evidence-based findings.
- [ ] Confirm fourth Git commit and session completion.


- [06 — Feature Engineering](docs/06_feature_engineering.md): calendar predictors, historical features, availability checks and leakage prevention.

- [07 - Baseline Forecasting Models](docs/07_baseline_models.md)

- [Linear Regression](docs/08_linear_regression.md)

- [Random Forest](docs/09_random_forest.md)

- [XGBoost Regression](docs/10_xgboost.md)

- [Hyperparameter Tuning](docs/12_hyperparameter_tuning.md)

- [Model Evaluation and Error Diagnostics](docs/13_model_evaluation.md)

- [Final Model Selection and Holdout Evaluation](docs/14_final_model_selection.md)

#### Upcoming Activities

- [ ] Add outstanding quantitative outlier and promotional analysis results.
- [ ] Trend and seasonality analysis.
- [ ] Exploratory analysis consolidation.
- [ ] Feature engineering.
- [ ] Baseline model development.
- [ ] Machine Learning model training.
- [ ] Temporal validation.
- [ ] Model comparison.
- [ ] Dashboard development.
- [ ] Deployment.

## 17. Project Status

| Indicator | Status |
|---|---|
| Project start | December 14, 2026 |
| Last update | December 17, 2026 |
| Current phase | Time Series Analysis |
| Study sessions completed | 3 (Day 4 in progress) |
| Development hours completed | 9 confirmed |
| Planned project hours | 60 |
| Machine Learning models | Not trained yet |
| Overall status | In development |

## 18. References

- Kaggle — Store Sales Time Series Forecasting
  https://www.kaggle.com/competitions/store-sales-time-series-forecasting

- Pandas Documentation
  https://pandas.pydata.org/docs/

- NumPy Documentation
  https://numpy.org/doc/

- Matplotlib Documentation
  https://matplotlib.org/stable/

- Scikit-learn Documentation
  https://scikit-learn.org/stable/

- Forecasting: Principles and Practice
  https://otexts.com/fpp3/

## 19. Author

**Sérgio Luiz Camargo Peres**

Control and Automation Engineer | Data Analytics | Business Intelligence | Machine Learning

Professional background in commercial intelligence, pricing analytics, business performance, and data-driven decision-making.

- LinkedIn: https://www.linkedin.com/in/sergioperess
- GitHub: https://github.com/sergioperess

---

*This project is under active development and uses publicly available data for educational and portfolio purposes.*
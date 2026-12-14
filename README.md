# Sales Forecasting & Demand Intelligence

## 1. Project Overview

This project aims to develop a Machine Learning solution for retail sales forecasting, supporting data-driven decisions related to inventory management, demand planning, and commercial performance.

The project combines exploratory data analysis, statistics, time series forecasting, feature engineering, and predictive modeling.

## 2. Business Problem

Retail companies need to anticipate future sales to improve inventory planning, reduce stock shortages, minimize excess inventory, and optimize commercial strategies.

This project investigates how historical sales data, promotional activities, store characteristics, and temporal patterns can be used to forecast future sales.

## 3. Project Objectives

- Understand historical sales behavior.
- Identify trends, seasonality, and sales patterns.
- Perform exploratory data analysis (EDA).
- Investigate missing values, duplicate records, and potential outliers.
- Develop and compare Machine Learning models.
- Evaluate model performance using appropriate forecasting metrics.
- Build an interactive application for sales forecasting.
- Support data-driven business decisions.

## 4. Dataset

The project uses the Store Sales — Time Series Forecasting dataset, available on Kaggle.

Source: https://www.kaggle.com/competitions/store-sales-time-series-forecasting

The dataset contains historical sales information from Corporación Favorita, a supermarket chain in Ecuador.

### Main Features

| Column | Description |
|---|---|
| id | Unique record identifier |
| date | Sales date |
| store_nbr | Store identifier |
| family | Product family |
| sales | Observed sales volume |
| onpromotion | Number of products on promotion |

The target variable is `sales`.

The forecasting granularity is defined by date, store, and product family.

The initial forecasting horizon is 15 days.

## 5. Exploratory Data Analysis

### Initial Descriptive Statistics

| Metric | Value |
|---|---:|
| Observations | 3,000,888 |
| Mean | 357.78 |
| Standard deviation | 1,102.00 |
| Minimum | 0.00 |
| First quartile | 0.00 |
| Median | 11.00 |
| Third quartile | 195.85 |
| Maximum | 124,717.00 |

### Preliminary Findings

- The difference between the mean and median suggests a positively skewed sales distribution.
- Sales volumes exhibit substantial variability.
- At least 25% of the observations have zero sales.
- Extremely high sales values require further investigation before being classified as outliers.
- Zero sales do not necessarily indicate a lack of demand, as they may also reflect inventory shortages or store closures.

These findings will support subsequent data preprocessing, feature engineering, and model selection decisions.

## 6. Methodology

The project will follow a structured Machine Learning workflow:

1. Business problem definition.
2. Data collection.
3. Exploratory data analysis.
4. Data cleaning and preprocessing.
5. Feature engineering.
6. Chronological data splitting.
7. Baseline model development.
8. Machine Learning model training.
9. Hyperparameter tuning.
10. Model evaluation and comparison.
11. Application development.
12. Documentation and deployment.

Special attention will be given to temporal validation and data leakage prevention.

## 7. Planned Machine Learning Models

- Naive Forecasting Baseline
- Seasonal Naive Baseline
- Linear Regression
- Random Forest Regressor
- XGBoost Regressor

Models will be compared using consistent validation periods and evaluation metrics.

## 8. Evaluation Metrics

The following metrics are planned:

- MAE — Mean Absolute Error
- RMSE — Root Mean Squared Error
- WAPE — Weighted Absolute Percentage Error

The selection of the final model will consider predictive performance, interpretability, computational complexity, and business applicability.

## 9. Technologies

### Initial Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Jupyter Notebook
- Git
- GitHub

### Planned Technologies

- XGBoost
- Plotly
- Streamlit
- Docker

## 10. Project Structure

    sales-demand-forecasting/
    ├── data/
    │   ├── raw/
    │   └── processed/
    ├── notebooks/
    │   └── 01_data_exploration.ipynb
    ├── src/
    ├── models/
    ├── reports/
    ├── .gitignore
    ├── requirements.txt
    └── README.md

## 11. Project Roadmap

- [x] Define the business problem
- [x] Select the dataset
- [x] Identify the target variable
- [x] Generate initial descriptive statistics
- [ ] Complete exploratory data analysis
- [ ] Complete data preprocessing
- [ ] Develop temporal features
- [ ] Implement baseline models
- [ ] Train Machine Learning models
- [ ] Evaluate and compare models
- [ ] Optimize model performance
- [ ] Develop interactive application
- [ ] Configure Docker
- [ ] Publish the final solution

## 12. Project Status

In development — initial exploratory data analysis.

## 13. Author

Sérgio Luiz Camargo Peres

Control and Automation Engineer | Data Analytics | Business Intelligence | Data Science

- LinkedIn: https://www.linkedin.com/in/sergioperess
- GitHub: https://github.com/sergioperess
# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from IPython.display import display
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
# %%

df = pd.read_csv(
    "../data/processed/train_features.csv",
    parse_dates=["date"]
)

df = df.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

display(df.head())
print(df.shape)
# %%

# Seleção das features e validação temporal
# mesmas features e o mesmo período de validação utilizados na regressão linear
target = "sales"

categorical_features = [
    "store_nbr",
    "family",
    "day_of_week",
    "month"
]

numerical_features = [
    "onpromotion",
    "sales_lag_28"
]

features = (
    categorical_features
    + numerical_features
)

holdout_start = pd.Timestamp("2017-08-01")
validation_start = pd.Timestamp("2017-07-17")

df_dev = df[
    df["date"] < holdout_start
].copy()

train = df_dev[
    df_dev["date"] < validation_start
].copy()

validation = df_dev[
    df_dev["date"] >= validation_start
].copy()

X_train = train[features]
y_train = train[target]

X_val = validation[features]
y_val = validation[target]

assert train["date"].max() < validation["date"].min()

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
# %%

# Construção do pipeline
numerical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="median")
    )
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent")
    ),
    (
        "encoder",
        OneHotEncoder(
            handle_unknown="ignore",
            dtype=np.float32
        )
    )
])

preprocessor = ColumnTransformer([
    (
        "numerical",
        numerical_pipeline,
        numerical_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])
# %%

# Treinamento do Random Forest
rf_model = Pipeline([
    (
        "preprocessor",
        preprocessor
    ),
    (
        "regressor",
        RandomForestRegressor(
            n_estimators=30,
            max_depth=12,
            min_samples_leaf=20,
            max_features=0.7,
            max_samples=0.2,
            bootstrap=True,
            random_state=42,
            n_jobs=2
        )
    )
])
# %%

# Treinamento
start_time = time.perf_counter()

rf_model.fit(X_train, y_train)

training_time = (
    time.perf_counter() - start_time
)

print(
    f"Training time: {training_time:.2f} seconds"
)
# %%

# Previsões
y_pred_rf = rf_model.predict(X_val)

print("Minimum:", y_pred_rf.min())
print("Maximum:", y_pred_rf.max())

print(
    "Negative predictions:",
    (y_pred_rf < 0).sum()
)
# %%

# Avaliação do modelo
def evaluate_model(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    denominator = np.abs(y_true).sum()

    return {
        "MAE": mean_absolute_error(
            y_true, y_pred
        ),
        "RMSE": np.sqrt(
            mean_squared_error(
                y_true, y_pred
            )
        ),
        "WAPE (%)": (
            np.abs(y_true - y_pred).sum()
            / denominator * 100
            if denominator > 0
            else np.nan
        ),
        "R2": r2_score(
            y_true, y_pred
        )
    }

rf_results = evaluate_model(
    y_val,
    y_pred_rf
)

rf_results["Training Time (s)"] = training_time

display(
    pd.DataFrame(
        [rf_results],
        index=["Random Forest"]
    ).round(4)
)
# %%

# Investigação de overfitting
train_sample = train.sample(
    n=min(100000, len(train)),
    random_state=42
)

y_pred_train = rf_model.predict(
    train_sample[features]
)

train_metrics = evaluate_model(
    train_sample[target],
    y_pred_train
)

validation_metrics = evaluate_model(
    y_val,
    y_pred_rf
)

generalization_analysis = pd.DataFrame([
    {
        "Dataset": "Training Sample",
        **train_metrics
    },
    {
        "Dataset": "Validation",
        **validation_metrics
    }
])

display(
    generalization_analysis.round(4)
)
# %%

# Importância das features
feature_names = (
    rf_model.named_steps["preprocessor"]
    .get_feature_names_out()
)

importances = (
    rf_model.named_steps["regressor"]
    .feature_importances_
)

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
})

feature_importance = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(drop=True)
)

display(feature_importance.head(20))
# %%

top_features = (
    feature_importance
    .head(15)
    .sort_values("importance")
)

plt.figure(figsize=(12, 7))

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
# %%

# Análise comercial das previsões
rf_predictions = validation[
    ["date", "store_nbr", "family", "sales"]
].copy()

rf_predictions["prediction"] = y_pred_rf

rf_predictions["residual"] = (
    rf_predictions["sales"]
    - rf_predictions["prediction"]
)

rf_predictions["absolute_error"] = (
    rf_predictions["residual"].abs()
)
# %%

daily_comparison = (
    rf_predictions
    .groupby("date")[["sales", "prediction"]]
    .sum()
)

daily_comparison.plot(
    figsize=(14, 6),
    marker="o",
    title="Random Forest - Actual vs Predicted"
)

plt.ylabel("Sales")
plt.grid(alpha=0.3)
plt.show()
# %%

# Desempenho por família
family_performance = (
    rf_predictions
    .groupby("family")
    .agg(
        total_sales=("sales", "sum"),
        predicted_sales=("prediction", "sum"),
        total_error=("absolute_error", "sum"),
        mae=("absolute_error", "mean"),
        records=("sales", "size")
    )
)

family_performance["wape_pct"] = (
    family_performance["total_error"]
    / family_performance["total_sales"].replace(
        0, np.nan
    )
    * 100
)

family_performance = (
    family_performance
    .sort_values(
        "wape_pct",
        ascending=False
    )
)

display(family_performance.round(2))
# %%

# Família com maior WAPE
highest_wape = family_performance.sort_values(
    "wape_pct",
    ascending=False
).head(1)

display(highest_wape)

# Família com maior erro absoluto acumulado
highest_error = family_performance.sort_values(
    "total_error",
    ascending=False
).head(1)

display(highest_error)

# Família com maior volume de vendas
highest_sales = family_performance.sort_values(
    "total_sales",
    ascending=False
).head(1)

display(highest_sales)

# Consolidando os resultados em uma única tabela
commercial_analysis = pd.DataFrame([
    {
        "Indicator": "Highest WAPE",
        "Family": highest_wape.index[0],
        "Value": highest_wape["wape_pct"].iloc[0],
        "Unit": "%"
    },
    {
        "Indicator": "Highest Absolute Error",
        "Family": highest_error.index[0],
        "Value": highest_error["total_error"].iloc[0],
        "Unit": "Sales"
    },
    {
        "Indicator": "Highest Sales Volume",
        "Family": highest_sales.index[0],
        "Value": highest_sales["total_sales"].iloc[0],
        "Unit": "Sales"
    }
])

display(commercial_analysis.round(4))


# %%

previous_results = pd.read_csv(
    "../reports/linear_regression_results.csv"
)

rf_results = pd.DataFrame([{
    "model": "random_forest",
    "MAE": 75.5952,
    "RMSE": 251.4113,
    "WAPE_pct": 16.0983
}])

model_comparison = pd.concat(
    [previous_results, rf_results],
    ignore_index=True
)

model_comparison = model_comparison.drop_duplicates(
    subset="model",
    keep="last"
)

baseline_wape = model_comparison.loc[
    model_comparison["model"] == "seasonal_naive",
    "WAPE_pct"
].iloc[0]

model_comparison["gain_vs_baseline_pct"] = (
    (baseline_wape - model_comparison["WAPE_pct"])
    / baseline_wape * 100
)

model_comparison = model_comparison.sort_values(
    "WAPE_pct"
).reset_index(drop=True)

display(model_comparison.round(4))

# %%

model_comparison.to_csv(
    "../reports/random_forest_results.csv",
    index=False
)

feature_importance.to_csv(
    "../reports/random_forest_importance.csv",
    index=False
)

rf_predictions.to_csv(
    "../reports/random_forest_predictions.csv",
    index=False
)
# %%

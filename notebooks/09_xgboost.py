# %%
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost as xgb

from IPython.display import display
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("XGBoost version:", xgb.__version__)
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
# Seleção das features e separação temporal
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
# %%

holdout_start = pd.Timestamp("2017-08-01")
validation_start = pd.Timestamp("2017-07-17")

train = df[
    df["date"] < validation_start
].copy()

validation = df[
    (df["date"] >= validation_start)
    & (df["date"] < holdout_start)
].copy()

assert len(train) > 0
assert len(validation) > 0

assert (
    train["date"].max()
    < validation["date"].min()
)

X_train = train[features].copy()
y_train = train[target].copy()

X_val = validation[features].copy()
y_val = validation[target].copy()
# %%

# Pré-processamento dos dados
# One-Hot Encoding: Variáveis Categóricas
for col in categorical_features:

    categories = pd.Index(
        X_train[col].dropna().unique()
    )

    category_type = pd.CategoricalDtype(
        categories=categories
    )

    X_train[col] = X_train[col].astype(
        category_type
    )

    X_val[col] = X_val[col].astype(
        category_type
    )

for col in numerical_features:

    X_train[col] = X_train[col].astype(
        "float32"
    )

    X_val[col] = X_val[col].astype(
        "float32"
    )

display(X_train.dtypes)
# %%

# Construção e treinamento do modelo
xgb_model = XGBRegressor(
    objective="reg:squarederror",

    n_estimators=100,
    learning_rate=0.05,

    max_depth=6,
    min_child_weight=10,

    subsample=0.8,
    colsample_bytree=0.8,

    reg_alpha=0,
    reg_lambda=1,

    tree_method="hist",
    enable_categorical=True,

    random_state=42,
    n_jobs=2
)
# %%

start_time = time.perf_counter()

xgb_model.fit(
    X_train,
    y_train
)

training_time = (
    time.perf_counter() - start_time
)

print(
    f"Training time: {training_time:.2f} s"
)
# %%

y_pred_xgb_raw = xgb_model.predict(X_val)

negative_count = (
    y_pred_xgb_raw < 0
).sum()

print("Negative predictions:", negative_count)

y_pred_xgb = np.maximum(
    y_pred_xgb_raw,
    0
)
# %%

# Avaliação do modelo
def evaluate_model(y_true, y_pred):

    y_true = np.asarray(
        y_true, dtype=float
    )

    y_pred = np.asarray(
        y_pred, dtype=float
    )

    assert y_true.shape == y_pred.shape
    assert np.isfinite(y_true).all()
    assert np.isfinite(y_pred).all()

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
# %%

'''
Considerando que os valores reais de vendas são sempre não negativos, 
substituir previsões negativas por zero reduz a distância entre o valor previsto e o valor observado.
Dessa forma, tanto o erro absoluto quanto o erro quadrático diminuem ou permanecem inalterados. 
Consequentemente, o MAE e o RMSE nunca aumentam após essa transformação. 
Além disso, o clipping garante que as previsões respeitem as restrições do problema de negócio.

'''

xgb_results = pd.DataFrame([
    {
        "Model": "XGBoost Raw",
        **evaluate_model(
            y_val, y_pred_xgb_raw
        )
    },
    {
        "Model": "XGBoost Clipped",
        **evaluate_model(
            y_val, y_pred_xgb
        )
    }
])

xgb_results["Training Time (s)"] = (
    training_time
)

display(xgb_results.round(4))

# %%

# Importância das features
feature_importance = pd.DataFrame({
    "feature": X_train.columns,
    "importance": (
        xgb_model.feature_importances_
    )
})

feature_importance = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
)

display(feature_importance)
# %%

feature_importance.sort_values(
    "importance"
).plot(
    x="feature",
    y="importance",
    kind="barh",
    figsize=(10, 6),
    legend=False
)

plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.show()
# %%

# Análise das previsões
xgb_predictions = validation[
    ["date", "store_nbr", "family", "sales"]
].copy()

xgb_predictions["prediction"] = (
    y_pred_xgb
)

xgb_predictions["error"] = (
    xgb_predictions["prediction"]
    - xgb_predictions["sales"]
)

xgb_predictions["absolute_error"] = (
    xgb_predictions["error"].abs()
)
# %%

# Desempenho por família
family_performance = (
    xgb_predictions
    .groupby("family")
    .agg(
        total_sales=("sales", "sum"),
        predicted_sales=("prediction", "sum"),
        absolute_error=("absolute_error", "sum"),
        signed_error=("error", "sum"),
        mae=("absolute_error", "mean")
    )
)

denominator = (
    family_performance["total_sales"]
    .replace(0, np.nan)
)

family_performance["wape_pct"] = (
    family_performance["absolute_error"]
    / denominator * 100
)

family_performance["bias_pct"] = (
    family_performance["signed_error"]
    / denominator * 100
)

display(
    family_performance
    .sort_values("wape_pct", ascending=False)
    .round(2)
)
# %%
# Comparação geral dos modelos
previous_results = pd.read_csv(
    "../reports/random_forest_results.csv"
)
# %%
keys = ["date", "store_nbr", "family"]

rf_predictions = pd.read_csv(
    "../reports/random_forest_predictions.csv",
    parse_dates=["date"]
)

assert not rf_predictions.duplicated(keys).any()
assert not xgb_predictions.duplicated(keys).any()

key_comparison = rf_predictions[keys].merge(
    xgb_predictions[keys],
    on=keys,
    how="outer",
    indicator=True,
    validate="one_to_one"
)

assert key_comparison["_merge"].eq("both").all()
# %%

previous_results = pd.read_csv(
    "../reports/random_forest_results.csv"
)

column_mapping = {
    "Model": "model",
    "WAPE (%)": "WAPE_pct",
    "R²": "R2",
    "Training Time (s)": "training_time_sec"
}

previous_results = previous_results.rename(
    columns=column_mapping
)

xgb_results = xgb_results.rename(
    columns=column_mapping
)

display(previous_results)
display(xgb_results)


# %%

model_comparison = pd.concat(
    [previous_results, xgb_results],
    ignore_index=True
)

# Padronizar os nomes dos modelos
model_comparison["model"] = (
    model_comparison["model"]
    .str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
)

model_comparison = model_comparison.drop_duplicates(
    subset="model",
    keep="last"
)

# Identificar o WAPE da baseline
baseline_wape = model_comparison.loc[
    model_comparison["model"] == "seasonal_naive",
    "WAPE_pct"
].iloc[0]

# Calcular o ganho em relação à baseline
model_comparison["gain_vs_baseline_pct"] = (
    (baseline_wape - model_comparison["WAPE_pct"])
    / baseline_wape * 100
)

# Ordenar os modelos
model_comparison = (
    model_comparison
    .sort_values("WAPE_pct")
    .reset_index(drop=True)
)

display(model_comparison.round(4))
# %%

from pathlib import Path

Path("../reports").mkdir(
    parents=True,
    exist_ok=True
)

model_comparison.to_csv(
    "../reports/model_comparison.csv",
    index=False
)

xgb_predictions.to_csv(
    "../reports/xgboost_predictions.csv",
    index=False
)

feature_importance.to_csv(
    "../reports/xgboost_importance.csv",
    index=False
)

family_performance.to_csv(
    "../reports/xgboost_family_performance.csv"
)

# %%

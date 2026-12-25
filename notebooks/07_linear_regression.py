# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from IPython.display import display

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# %%

df = pd.read_csv(
    "../data/processed/train_features.csv",
    parse_dates=["date"]
)
# %%

# uma janela de treinamento de 365 dias corridos
cutoff = pd.Timestamp("2017-08-01")

validation_start = cutoff - pd.Timedelta(days=15)

origin = validation_start - pd.Timedelta(days=1)

df_dev = df[df["date"] < cutoff].copy()

history = df_dev[
    df_dev["date"] <= origin
].copy()

train = history[
    history["date"] > origin - pd.Timedelta(days=365)
].copy()

validation = df_dev[
    df_dev["date"] >= validation_start
].copy()

assert not train.empty
assert not validation.empty

assert train["date"].max() < validation["date"].min()

assert validation["date"].max() < cutoff
# %%

# datas iniciais e finais e quantidade de dias observados em train e validation
temporal_split = pd.DataFrame({
    "Train": {
        "initial_date": train["date"].min(),
        "final_date": train["date"].max(),
        "total_records": len(train),
        "observed_days": train["date"].nunique()
    },
    "Validation": {
        "initial_date": validation["date"].min(),
        "final_date": validation["date"].max(),
        "total_records": len(validation),
        "observed_days": validation["date"].nunique()
    }
})

display(temporal_split)

# %%
assert len(train) > 0
assert len(validation) > 0

assert train["date"].max() < validation["date"].min()

assert validation["date"].nunique() == 15

assert validation["date"].max() < cutoff

print("Temporal split validation: PASS")
# %%

from pathlib import Path

Path("../reports").mkdir(parents=True, exist_ok=True)

temporal_split.to_csv(
    "../reports/linear_regression_temporal_split.csv"
)
# %%

categorical_features = [
    "store_nbr",
    "family",
    "day_of_week",
    "month"
]

calendar_numeric = [
    "time_idx"
]

historical_numeric = [
    "time_idx",
    "sales_lag_15",
    "sales_lag_28",
    "sales_roll_mean_7_shift15",
    "sales_roll_std_7_shift15"
]

target = "sales"
# %%

# Auditoria das variáveis selecionadas
selected_features = (
    categorical_features + historical_numeric
)

assert target not in selected_features

feature_audit = pd.DataFrame({
    "dtype": train[selected_features].dtypes,
    "missing_count": (
        train[selected_features].isna().sum()
    ),
    "missing_pct": (
        train[selected_features].isna().mean() * 100
    )
})

display(feature_audit.round(4))
# %%

# Função para construir os modelos
def build_model(numeric_features):

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                add_indicator=True
            )
        ),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore"
                ),
                categorical_features
            ),
            (
                "numeric",
                numeric_pipeline,
                numeric_features
            )
        ],
        sparse_threshold=1.0
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    return model
# %%

# Modelo A — Calendar Regression

features_a = (
    categorical_features + calendar_numeric
)

X_train_a = train[features_a]

X_val_a = validation[features_a]

y_train = train[target]

model_a = build_model(calendar_numeric)

model_a.fit(X_train_a, y_train)

pred_a_raw = model_a.predict(X_val_a)
# %%

# Modelo B — Historical Regression
features_b = (
    categorical_features + historical_numeric
)

X_train_b = train[features_b]

X_val_b = validation[features_b]

model_b = build_model(historical_numeric)

model_b.fit(X_train_b, y_train)

pred_b_raw = model_b.predict(X_val_b)
# %%

# Tratamento de previsões negativas
negative_predictions = pd.DataFrame({
    "model": [
        "linear_calendar",
        "linear_history"
    ],
    "negative_pct": [
        (pred_a_raw < 0).mean() * 100,
        (pred_b_raw < 0).mean() * 100
    ]
})

display(negative_predictions)
# %%

pred_a = np.maximum(pred_a_raw, 0)

pred_b = np.maximum(pred_b_raw, 0)
# %%

# Função de avaliação
def evaluate_forecast(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    errors = y_true - y_pred

    mae = np.abs(errors).mean()

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    denominator = np.abs(y_true).sum()

    wape = (
        np.abs(errors).sum()
        / denominator * 100
        if denominator != 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape
    }
# %%

# Calcular as métricas
y_val = validation[target]

linear_results = pd.DataFrame([
    {
        "model": "linear_calendar",
        **evaluate_forecast(y_val, pred_a)
    },
    {
        "model": "linear_history",
        **evaluate_forecast(y_val, pred_b)
    }
])

display(linear_results.round(4))
# %%

# Comparação com as baselines
baseline_results = pd.read_csv(
    "../reports/baseline_results.csv"
)

metric_columns = [
    "model",
    "MAE",
    "RMSE",
    "WAPE_pct"
]

comparison = pd.concat([
    baseline_results[metric_columns],
    linear_results[metric_columns]
], ignore_index=True)

comparison = (
    comparison
    .sort_values("MAE")
    .reset_index(drop=True)
)

display(comparison.round(4))
# %%

# Calcular o ganho de desempenho
best_baseline_mae = (
    baseline_results["MAE"].min()
)

comparison["gain_vs_baseline_pct"] = (
    (
        best_baseline_mae - comparison["MAE"]
    ) / best_baseline_mae * 100
    if best_baseline_mae > 0
    else np.nan
)

display(comparison.round(4))
# %%

# Comparação gráfica
comparison.set_index("model")["MAE"].plot(
    kind="bar",
    figsize=(12, 5),
    title="Forecasting Model Comparison",
    grid=True
)

plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()
# %%

# Criar uma tabela de previsões
scored = validation[
    ["date", "store_nbr", "family", "sales"]
].copy()

scored["linear_calendar"] = pred_a

scored["linear_history"] = pred_b

scored["residual"] = (
    scored["sales"] - scored["linear_history"]
)

scored["absolute_error"] = (
    scored["residual"].abs()
)

display(scored.head())
# %%

# Distribuição dos resíduos
scored["residual"].hist(
    bins=100,
    figsize=(12, 5)
)

plt.axvline(
    0,
    linestyle="--",
    color="red"
)

plt.title("Linear Regression - Residual Distribution")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.show()
# %%

# Avaliação por família
family_evaluation = (
    scored.groupby("family")
    .agg(
        actual_sales=("sales", "sum"),
        predicted_sales=("linear_history", "sum"),
        MAE=("absolute_error", "mean"),
        mean_residual=("residual", "mean"),
        total_absolute_error=("absolute_error", "sum")
    )
)

family_evaluation["WAPE_pct"] = (
    family_evaluation["total_absolute_error"]
    / family_evaluation["actual_sales"].replace(0, np.nan)
    * 100
)

display(
    family_evaluation
    .sort_values("MAE", ascending=False)
    .round(4)
)
# %%

# Avaliação por horizonte
scored["horizon"] = (
    scored["date"] - origin
).dt.days

horizon_evaluation = (
    scored.groupby("horizon")
    .agg(
        MAE=("absolute_error", "mean"),
        mean_residual=("residual", "mean")
    )
)

display(horizon_evaluation.round(4))

horizon_evaluation["MAE"].plot(
    figsize=(12, 5),
    marker="o",
    title="MAE by Forecast Horizon",
    grid=True
)

plt.xlabel("Forecast Horizon")
plt.ylabel("MAE")
plt.show()
# %%

# Qual dos cinco métodos apresentou o menor MAE e RMSE
best_mae = comparison.loc[comparison["MAE"].idxmin()]
best_rmse = comparison.loc[comparison["RMSE"].idxmin()]

print(f"Best MAE: {best_mae['model']} — {best_mae['MAE']:.4f}")
print(f"Best RMSE: {best_rmse['model']} — {best_rmse['RMSE']:.4f}")

display(comparison.round(4))
# %%

# As variáveis históricas melhoraram a regressão linear?
'''
- Ganho positivo: as variáveis históricas reduziram o erro.
- Ganho negativo: as variáveis históricas aumentaram o erro.
- Ganho igual a zero: não houve melhoria no MAE.

'''

linear_calendar = comparison.loc[
    comparison["model"] == "linear_calendar"
].iloc[0]

linear_history = comparison.loc[
    comparison["model"] == "linear_history"
].iloc[0]

historical_gain = (
    (linear_calendar["MAE"] - linear_history["MAE"])
    / linear_calendar["MAE"] * 100
)

print(f"MAE without historical features: {linear_calendar['MAE']:.4f}")
print(f"MAE with historical features: {linear_history['MAE']:.4f}")
print(f"Historical features gain: {historical_gain:.2f}%")
# %%    

# Qual foi o ganho sobre a melhor baseline?
benchmark_mae = 67.2037

best_linear = comparison[
    comparison["model"].isin([
        "linear_calendar",
        "linear_history"
    ])
].sort_values("MAE").iloc[0]

gain_vs_baseline = (
    (benchmark_mae - best_linear["MAE"])
    / benchmark_mae * 100
)

print(f"Best linear model: {best_linear['model']}")
print(f"Baseline MAE: {benchmark_mae:.4f}")
print(f"Linear regression MAE: {best_linear['MAE']:.4f}")
print(f"Gain vs baseline: {gain_vs_baseline:.2f}%")

# %%

# Quais famílias apresentaram maior WAPE?
worst_families = (
    family_evaluation
    .reset_index()
    .dropna(subset=["WAPE_pct"])
    .sort_values("WAPE_pct", ascending=False)
    .head(10)
)

display(worst_families.round(4))
# %%
worst_families.sort_values("WAPE_pct").plot(
    kind="barh",
    x="family",
    y="WAPE_pct",
    figsize=(10, 6),
    legend=False,
    title="Top 10 Product Families by WAPE"
)

plt.xlabel("WAPE (%)")
plt.ylabel("Product Family")
plt.tight_layout()
plt.show()
# %%

# O modelo tende a superestimar ou subestimar as vendas?

mean_residual = scored["residual"].mean()

underestimation_pct = (
    scored["residual"] > 0
).mean() * 100

overestimation_pct = (
    scored["residual"] < 0
).mean() * 100

exact_prediction_pct = (
    scored["residual"] == 0
).mean() * 100

if np.isclose(mean_residual, 0):
    bias = "Approximately unbiased"
elif mean_residual > 0:
    bias = "Underestimation"
else:
    bias = "Overestimation"

print(f"Mean residual: {mean_residual:.4f}")
print(f"Underestimation: {underestimation_pct:.2f}%")
print(f"Overestimation: {overestimation_pct:.2f}%")
print(f"Exact predictions: {exact_prediction_pct:.2f}%")
print(f"Model bias: {bias}")
# %%

# O erro aumenta em previsões mais distantes?
early_mae = scored.loc[
    scored["horizon"].between(1, 5),
    "absolute_error"
].mean()

late_mae = scored.loc[
    scored["horizon"].between(11, 15),
    "absolute_error"
].mean()

horizon_error_change = (
    (late_mae - early_mae) / early_mae * 100
)

worst_horizon = horizon_evaluation["MAE"].idxmax()

horizon_correlation = (
    horizon_evaluation.reset_index()["horizon"]
    .corr(horizon_evaluation.reset_index()["MAE"])
)

print(f"MAE — First 5 days: {early_mae:.4f}")
print(f"MAE — Last 5 days: {late_mae:.4f}")
print(f"Error variation: {horizon_error_change:.2f}%")
print(f"Worst forecast horizon: Day {worst_horizon}")
print(f"Horizon-error correlation: {horizon_correlation:.4f}")
# %%

horizon_evaluation["MAE"].plot(
    kind="line",
    marker="o",
    figsize=(12, 5),
    title="MAE by Forecast Horizon"
)

plt.xlabel("Forecast Horizon (days)")
plt.ylabel("MAE")
plt.xticks(range(1, 16))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# %%

# Código para consolidar todos os resultados
results_table = pd.DataFrame({
    "Indicator": [
        "Best overall model by MAE",
        "Lowest MAE",
        "Best overall model by RMSE",
        "Lowest RMSE",
        "Best linear regression model",
        "Historical features gain (%)",
        "Gain vs Seasonal Naive (%)",
        "Family with highest WAPE",
        "Highest family WAPE (%)",
        "Mean residual",
        "Model bias",
        "Underestimation (%)",
        "Overestimation (%)",
        "MAE — First 5 days",
        "MAE — Last 5 days",
        "Horizon error variation (%)",
        "Worst forecast horizon",
        "Horizon-error correlation"
    ],
    "Result": [
        best_mae["model"],
        round(best_mae["MAE"], 4),
        best_rmse["model"],
        round(best_rmse["RMSE"], 4),
        best_linear["model"],
        round(historical_gain, 4),
        round(gain_vs_baseline, 4),
        worst_families.iloc[0]["family"],
        round(worst_families.iloc[0]["WAPE_pct"], 4),
        round(mean_residual, 4),
        bias,
        round(underestimation_pct, 4),
        round(overestimation_pct, 4),
        round(early_mae, 4),
        round(late_mae, 4),
        round(horizon_error_change, 4),
        worst_horizon,
        round(horizon_correlation, 4)
    ]
})

display(results_table)
# %%

from pathlib import Path

Path("../reports").mkdir(parents=True, exist_ok=True)

results_table.to_csv(
    "../reports/linear_regression_analysis.csv",
    index=False
)

print(results_table.to_markdown(index=False))
# %%

Path("../reports").mkdir(
    parents=True,
    exist_ok=True
)

comparison.to_csv(
    "../reports/linear_regression_results.csv",
    index=False
)

negative_predictions.to_csv(
    "../reports/negative_predictions.csv",
    index=False
)

family_evaluation.to_csv(
    "../reports/linear_family_evaluation.csv"
)

horizon_evaluation.to_csv(
    "../reports/linear_horizon_evaluation.csv"
)

print(
    comparison.round(4).to_markdown(index=False)
)
# %%

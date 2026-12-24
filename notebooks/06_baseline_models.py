# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from IPython.display import display

# %%

df = pd.read_csv(
    "../data/processed/train_clean.csv",
    parse_dates=["date"]
)

keys = ["store_nbr", "family"]

cutoff = pd.Timestamp("2017-08-01")

df_dev = df[df["date"] < cutoff].copy()

validation_start = cutoff - pd.Timedelta(days=15)

origin = validation_start - pd.Timedelta(days=1)

history = df_dev[
    df_dev["date"] <= origin
].copy()

validation = df_dev[
    df_dev["date"] >= validation_start
].copy()

assert not history.empty
assert not validation.empty

assert history["date"].max() < validation["date"].min()
assert validation["date"].max() < cutoff

assert not df_dev.duplicated(
    keys + ["date"]
).any()

# %%

temporal_split = pd.DataFrame({
    "History": {
        "initial_date": history["date"].min(),
        "final_date": history["date"].max(),
        "total_records": len(history),
        "observed_days": history["date"].nunique()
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

assert len(history) + len(validation) == len(df_dev)

assert history["date"].max() < validation["date"].min()

assert validation["date"].nunique() == 15

assert validation["date"].max() < cutoff

print("Temporal split validation: PASS")
# %%

# Naive Forecast

# última venda observada de cada combinação de loja e família
last_sales = (
    history
    .sort_values("date")
    .groupby(keys, as_index=False)
    .tail(1)
    [keys + ["sales"]]
    .rename(columns={"sales": "naive"})
)

display(last_sales.head())      
# %%

predictions = validation[
    keys + ["date"]
].copy()

predictions = predictions.merge(
    last_sales,
    on=keys,
    how="left",
    validate="many_to_one"
)

assert predictions["naive"].notna().all()

display(predictions.head()) 
# %%

# Seasonal Naive

# sete dias corridos anteriores à primeira data de previsão
recent_history = history[
    history["date"].between(
        origin - pd.Timedelta(days=6),
        origin
    )
].copy()

recent_history["weekday"] = (
    recent_history["date"].dt.day_of_week
)

predictions["weekday"] = (
    predictions["date"].dt.day_of_week
)
# %%

# tabela com as vendas históricas de cada dia da semana
seasonal_reference = recent_history[
    keys + ["weekday", "sales"]
].rename(
    columns={"sales": "seasonal_naive"}
)

predictions = predictions.merge(
    seasonal_reference,
    on=keys + ["weekday"],
    how="left",
    validate="many_to_one"
)
# %%

predictions["seasonal_naive_fallback"] = (
    predictions["seasonal_naive"].isna()
)

predictions["seasonal_naive"] = (
    predictions["seasonal_naive"]
    .fillna(predictions["naive"])
)
# %%

monday_predictions = predictions[
    (predictions["store_nbr"] == 1) &
    (predictions["family"] == "GROCERY I") &
    (predictions["weekday"] == 0)
].sort_values("date")

display(
    monday_predictions[
        ["date", "store_nbr", "family", "seasonal_naive"]
    ]
)
# %%

same_predictions = (
    monday_predictions["seasonal_naive"].nunique() == 1
)

print(f"Same predictions: {same_predictions}")
# %%

historical_monday = history[
    (history["store_nbr"] == 1) &
    (history["family"] == "GROCERY I") &
    (history["date"] == pd.Timestamp("2017-07-10"))
]

display(historical_monday[["date", "sales"]])

assert len(historical_monday) == 1
assert len(monday_predictions) == 3

assert np.allclose(
    monday_predictions["seasonal_naive"],
    historical_monday["sales"].iloc[0]
)

print("Seasonal Naive validation: PASS")
# %%

# média histórica
mean_reference = (
    recent_history
    .groupby(keys, as_index=False)["sales"]
    .mean()
    .rename(columns={"sales": "mean_7"})
)

predictions = predictions.merge(
    mean_reference,
    on=keys,
    how="left",
    validate="many_to_one"
)

predictions["mean_7_fallback"] = (
    predictions["mean_7"].isna()
)

predictions["mean_7"] = (
    predictions["mean_7"]
    .fillna(predictions["naive"])
)

display(predictions.head(15))
# %%

# Avaliação dos modelos
scored = predictions.merge(
    validation[keys + ["date", "sales"]],
    on=keys + ["date"],
    how="left",
    validate="one_to_one"
)

assert len(scored) == len(validation)

assert scored[
    ["sales", "naive", "seasonal_naive", "mean_7"]
].notna().all().all()
# %%

def evaluate_forecast(y_true, y_pred):

    errors = y_true - y_pred

    mae = errors.abs().mean()

    rmse = np.sqrt(
        (errors ** 2).mean()
    )

    denominator = y_true.abs().sum()

    wape = (
        errors.abs().sum() / denominator * 100
        if denominator != 0
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_pct": wape
    }
# %%

models = [
    "naive",
    "seasonal_naive",
    "mean_7"
]

results = []

for model in models:

    metrics = evaluate_forecast(
        scored["sales"],
        scored[model]
    )

    results.append({
        "model": model,
        **metrics
    })

baseline_results = (
    pd.DataFrame(results)
    .sort_values("MAE")
    .reset_index(drop=True)
)

display(baseline_results.round(4))
# %%

fallback_summary = pd.DataFrame({
    "model": models,
    "fallback_rows": [
        0,
        scored["seasonal_naive_fallback"].sum(),
        scored["mean_7_fallback"].sum()
    ]
})

baseline_results = baseline_results.merge(
    fallback_summary,
    on="model",
    validate="one_to_one"
)

baseline_results["fallback_pct"] = (
    baseline_results["fallback_rows"]
    / len(scored) * 100
)

display(baseline_results.round(4))
# %%

baseline_results.set_index("model")[
    "MAE"
].plot(
    kind="bar",
    figsize=(10, 5),
    title="Baseline Models - MAE Comparison",
    grid=True
)

plt.ylabel("MAE")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()
# %%

best_baseline = baseline_results.loc[
    baseline_results["MAE"].idxmin()
]

baseline_comparison = baseline_results.copy()

for metric in ["MAE", "RMSE", "WAPE_pct"]:

    baseline_comparison[f"{metric}_reduction_pct"] = (
        (
            baseline_comparison[metric]
            - best_baseline[metric]
        )
        / baseline_comparison[metric] * 100
    )

display(baseline_comparison.round(4))
# %%

# Avaliação por família de produtos
family_results = []

for family, group in scored.groupby("family"):

    for model in models:

        metrics = evaluate_forecast(
            group["sales"],
            group[model]
        )

        family_results.append({
            "family": family,
            "model": model,
            **metrics
        })

family_results = pd.DataFrame(
    family_results
)

display(family_results.head(10))
# %%

# Melhor modelo por familia considerando o MAE
best_by_family = (
    family_results
    .sort_values("MAE")
    .drop_duplicates("family")
)

display(best_by_family)

display(
    best_by_family["model"].value_counts()
)
# %%

segment = scored[
    (scored["store_nbr"] == 1)
    & (scored["family"] == "GROCERY I")
].sort_values("date")

segment.set_index("date")[
    ["sales", "naive", "seasonal_naive", "mean_7"]
].plot(
    figsize=(15, 6),
    title="Actual Sales vs Baseline Forecasts",
    grid=True,
    marker="o"
)

plt.ylabel("Sales")
plt.show()
# %%

Path("../reports").mkdir(
    parents=True,
    exist_ok=True
)

baseline_results.to_csv(
    "../reports/baseline_results.csv",
    index=False
)

family_results.to_csv(
    "../reports/baseline_family_results.csv",
    index=False
)

best_by_family.to_csv(
    "../reports/best_baseline_by_family.csv",
    index=False
)
# %%

print(
    baseline_results
    .round(4)
    .to_markdown(index=False)
)
# %%

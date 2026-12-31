# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from IPython.display import display

# %%
reports_path = Path("../reports")

predictions = pd.read_csv(
    reports_path / "backtest_predictions.csv",
    parse_dates=["date"]
)

backtest_results = pd.read_csv(
    reports_path / "backtest_folds.csv",
    parse_dates=[
        "validation_start",
        "validation_end"
    ]
)

backtest_summary = pd.read_csv(
    reports_path / "backtest_summary.csv"
)

display(predictions.head())
print(predictions.shape)
# %%

keys = [
    "fold",
    "date",
    "store_nbr",
    "family"
]

models = [
    "seasonal_naive",
    "linear_history",
    "random_forest",
    "xgboost"
]

assert set(predictions["model"]) == set(models)

assert predictions[keys + ["model"]].notna().all().all()

assert not predictions.duplicated(
    keys + ["model"]
).any()

assert np.isfinite(
    predictions[["sales", "prediction"]]
).all().all()

assert predictions["sales"].ge(0).all()
assert predictions["prediction"].ge(0).all()

assert predictions["date"].lt(
    pd.Timestamp("2017-08-01")
).all()
# %%

comparability = (
    predictions.groupby(keys)
    .agg(
        model_count=("model", "nunique"),
        actual_values=("sales", "nunique")
    )
)

assert comparability["model_count"].eq(
    len(models)
).all()

assert comparability["actual_values"].eq(1).all()

print("All comparability checks passed.")
# %%

# Engenharia dos indicadores de erro
predictions["error"] = (
    predictions["prediction"]
    - predictions["sales"]
)

predictions["absolute_error"] = (
    predictions["error"].abs()
)

predictions["squared_error"] = (
    predictions["error"] ** 2
)

predictions["underforecast"] = (
    predictions["error"] < 0
)

predictions["overforecast"] = (
    predictions["error"] > 0
)

display(predictions.head())
# %%

# Função reutilizável de avaliação
def calculate_metrics(data, group_columns):

    result = (
        data.groupby(group_columns)
        .agg(
            records=("sales", "size"),

            actual_sales=("sales", "sum"),

            predicted_sales=("prediction", "sum"),

            absolute_error=("absolute_error", "sum"),

            squared_error=("squared_error", "sum"),

            signed_error=("error", "sum"),

            underforecast_rate=(
                "underforecast", "mean"
            ),

            overforecast_rate=(
                "overforecast", "mean"
            )
        )
        .reset_index()
    )

    denominator = result["actual_sales"].replace(
        0, np.nan
    )

    result["MAE"] = (
        result["absolute_error"]
        / result["records"]
    )

    result["RMSE"] = np.sqrt(
        result["squared_error"]
        / result["records"]
    )

    result["WAPE_pct"] = (
        result["absolute_error"]
        / denominator * 100
    )

    result["bias_pct"] = (
        result["signed_error"]
        / denominator * 100
    )

    result["underforecast_pct"] = (
        result["underforecast_rate"] * 100
    )

    result["overforecast_pct"] = (
        result["overforecast_rate"] * 100
    )

    return result.drop(columns=[
        "underforecast_rate",
        "overforecast_rate"
    ])
# %%

model_evaluation = calculate_metrics(
    predictions,
    ["model"]
)

model_evaluation = model_evaluation.sort_values(
    "WAPE_pct"
).reset_index(drop=True)

display(model_evaluation[[
    "model",
    "MAE",
    "RMSE",
    "WAPE_pct",
    "bias_pct",
    "underforecast_pct",
    "overforecast_pct"
]].round(4))
# %%

metric_validation = model_evaluation.merge(
    backtest_summary[[
        "model",
        "pooled_WAPE_pct"
    ]],
    on="model",
    validate="one_to_one"
)

metric_validation["difference"] = (
    metric_validation["WAPE_pct"]
    - metric_validation["pooled_WAPE_pct"]
)

display(metric_validation[[
    "model",
    "WAPE_pct",
    "pooled_WAPE_pct",
    "difference"
]].round(6))

assert np.allclose(
    metric_validation["WAPE_pct"],
    metric_validation["pooled_WAPE_pct"],
    atol=0.0001,
    rtol=0
)
# %%

# Desempenho por família de produtos
family_performance = calculate_metrics(
    predictions,
    ["model", "family"]
)

total_model_error = (
    family_performance.groupby("model")[
        "absolute_error"
    ].transform("sum")
)

family_performance["error_contribution_pct"] = (
    family_performance["absolute_error"]
    / total_model_error.replace(0, np.nan)
    * 100
)

display(family_performance.head())
# %%

rf_family = family_performance[
    family_performance["model"] == "random_forest"
].copy()

display(
    rf_family.nlargest(
        10,
        "absolute_error"
    )[[
        "family",
        "actual_sales",
        "absolute_error",
        "WAPE_pct",
        "bias_pct",
        "error_contribution_pct"
    ]].round(4)
)
# %%

# Visualização da contribuição para o erro
rf_family.nlargest(
    10,
    "error_contribution_pct"
).sort_values(
    "error_contribution_pct"
).plot(
    kind="barh",
    x="family",
    y="error_contribution_pct",
    figsize=(10, 6),
    legend=False
)

plt.title("Random Forest - Error Contribution by Family")
plt.xlabel("Share of Total Absolute Error (%)")
plt.ylabel("Product Family")
plt.tight_layout()
plt.show()
# %%
# Desempenho por loja

store_performance = calculate_metrics(
    predictions,
    ["model", "store_nbr"]
)

total_store_error = (
    store_performance.groupby("model")[
        "absolute_error"
    ].transform("sum")
)

store_performance["error_contribution_pct"] = (
    store_performance["absolute_error"]
    / total_store_error.replace(0, np.nan)
    * 100
)

rf_store = store_performance[
    store_performance["model"] == "random_forest"
]

display(
    rf_store.nlargest(
        10,
        "absolute_error"
    ).round(4)
)
# %%

# Análise por horizonte de previsão
fold_dates = backtest_results[[
    "fold",
    "validation_start",
    "validation_end"
]].drop_duplicates()

assert not fold_dates.duplicated("fold").any()

predictions = predictions.merge(
    fold_dates,
    on="fold",
    how="left",
    validate="many_to_one"
)

assert predictions["date"].between(
    predictions["validation_start"],
    predictions["validation_end"]
).all()

predictions["horizon_day"] = (
    predictions["date"]
    - predictions["validation_start"]
).dt.days + 1

assert predictions["horizon_day"].between(
    1, 15
).all()

display(predictions[[
    "fold",
    "date",
    "validation_start",
    "horizon_day"
]].head())
# %%

horizon_performance = calculate_metrics(
    predictions,
    ["model", "horizon_day"]
)

horizon_comparison = horizon_performance.pivot(
    index="horizon_day",
    columns="model",
    values="WAPE_pct"
)

display(horizon_comparison.round(4))
# %%
predictions["horizon_group"] = np.where(
    predictions["horizon_day"] <= 5,
    "Days 1-5",
    np.where(
        predictions["horizon_day"] <= 10,
        "Days 6-10",
        "Days 11-15"
    )
)

horizon_group_performance = calculate_metrics(
    predictions,
    ["model", "horizon_group"]
)

display(
    horizon_group_performance.pivot(
        index="model",
        columns="horizon_group",
        values="WAPE_pct"
    ).round(4)
)
# %%

indicators = [
    (
        "Family with highest WAPE",
        rf_family,
        "family",
        "WAPE_pct",
        "%"
    ),
    (
        "Family with highest absolute error",
        rf_family,
        "family",
        "absolute_error",
        ""
    ),
    (
        "Family with highest error contribution",
        rf_family,
        "family",
        "error_contribution_pct",
        "%"
    ),
    (
        "Store with highest WAPE",
        rf_store,
        "store_nbr",
        "WAPE_pct",
        "%"
    ),
    (
        "Store with highest absolute error",
        rf_store,
        "store_nbr",
        "absolute_error",
        ""
    ),
    (
        "Family with highest overforecast bias",
        rf_family[rf_family["bias_pct"] > 0],
        "family",
        "bias_pct",
        "%"
    )
]

results = []

for indicator, df_analysis, dimension, metric, unit in indicators:

    valid = df_analysis.dropna(subset=[metric])

    if valid.empty:
        results.append({
            "Indicator": indicator,
            "Result": "Not applicable",
            "Value": np.nan,
            "Unit": unit
        })
        continue

    row = valid.loc[valid[metric].idxmax()]

    results.append({
        "Indicator": indicator,
        "Result": row[dimension],
        "Value": row[metric],
        "Unit": unit
    })

commercial_analysis = pd.DataFrame(results)

display(commercial_analysis.round(4))
# %%

# Avaliação agregada das vendas diárias
daily_predictions = (
    predictions.groupby([
        "model",
        "fold",
        "date"
    ])
    .agg(
        sales=("sales", "sum"),
        prediction=("prediction", "sum")
    )
    .reset_index()
)

daily_predictions["error"] = (
    daily_predictions["prediction"]
    - daily_predictions["sales"]
)

daily_predictions["absolute_error"] = (
    daily_predictions["error"].abs()
)

daily_predictions["squared_error"] = (
    daily_predictions["error"] ** 2
)

daily_predictions["underforecast"] = (
    daily_predictions["error"] < 0
)

daily_predictions["overforecast"] = (
    daily_predictions["error"] > 0
)

daily_performance = calculate_metrics(
    daily_predictions,
    ["model"]
)

display(daily_performance[[
    "model",
    "MAE",
    "RMSE",
    "WAPE_pct",
    "bias_pct"
]].round(4))
# %%
# Comparação das granularidades
granularity_comparison = (
    model_evaluation[[
        "model",
        "WAPE_pct"
    ]]
    .rename(columns={
        "WAPE_pct": "segment_WAPE_pct"
    })
    .merge(
        daily_performance[[
            "model",
            "WAPE_pct"
        ]].rename(columns={
            "WAPE_pct": "daily_WAPE_pct"
        }),
        on="model",
        validate="one_to_one"
    )
)

display(granularity_comparison.round(4))
# %%

# Comparação com a baseline por família
family_comparison = (
    family_performance.pivot(
        index="family",
        columns="model",
        values="absolute_error"
    )
)

family_comparison["rf_error_reduction"] = (
    family_comparison["seasonal_naive"]
    - family_comparison["random_forest"]
)

family_comparison["rf_gain_pct"] = (
    family_comparison["rf_error_reduction"]
    / family_comparison[
        "seasonal_naive"
    ].replace(0, np.nan)
    * 100
)

family_comparison["rf_beat_baseline"] = (
    family_comparison["rf_error_reduction"] > 0
)

display(
    family_comparison.sort_values(
        "rf_error_reduction",
        ascending=False
    ).round(4)
)
# %%

total_families = len(family_comparison)

rf_wins = (
    family_comparison["rf_beat_baseline"].sum()
)

print("Total families:", total_families)
print("Random Forest wins:", rf_wins)

print(
    "Win rate:",
    round(rf_wins / total_families * 100, 2),
    "%"
)
# %%

artifacts = {
    "model_evaluation.csv":
        model_evaluation,

    "model_error_by_family.csv":
        family_performance,

    "model_error_by_store.csv":
        store_performance,

    "model_error_by_horizon.csv":
        horizon_performance,

    "model_error_daily.csv":
        daily_performance,

    "model_family_baseline_comparison.csv":
        family_comparison.reset_index(),

    "model_granularity_comparison.csv":
        granularity_comparison
}

for filename, dataframe in artifacts.items():

    path = reports_path / filename

    dataframe.to_csv(
        path,
        index=False
    )

    print(f"Exported: {filename}")
# %%

pooled_metrics = model_evaluation[[
    "model",
    "MAE",
    "RMSE",
    "WAPE_pct",
    "bias_pct"
]].sort_values("WAPE_pct").copy()

pooled_metrics["direction"] = np.select(
    [
        pooled_metrics["bias_pct"] > 0,
        pooled_metrics["bias_pct"] < 0
    ],
    [
        "Overforecast",
        "Underforecast"
    ],
    default="Neutral"
)

display(pooled_metrics.round(4))
# %%

top_family = rf_family.loc[
    rf_family["error_contribution_pct"].idxmax()
]

top_store = rf_store.loc[
    rf_store["error_contribution_pct"].idxmax()
]

contribution_analysis = pd.DataFrame([
    {
        "dimension": "Family",
        "segment": top_family["family"],
        "absolute_error": top_family["absolute_error"],
        "error_contribution_pct": top_family["error_contribution_pct"]
    },
    {
        "dimension": "Store",
        "segment": top_store["store_nbr"],
        "absolute_error": top_store["absolute_error"],
        "error_contribution_pct": top_store["error_contribution_pct"]
    }
])

display(contribution_analysis.round(4))
# %%

horizon_results = horizon_performance.pivot(
    index="horizon_day",
    columns="model",
    values="WAPE_pct"
)

display(horizon_results.round(4))

horizon_summary = (
    horizon_performance.groupby("model")
    .agg(
        best_WAPE_pct=("WAPE_pct", "min"),
        worst_WAPE_pct=("WAPE_pct", "max"),
        mean_daily_WAPE_pct=("WAPE_pct", "mean"),
        std_daily_WAPE_pct=("WAPE_pct", "std")
    )
    .reset_index()
)

horizon_summary["best_day"] = (
    horizon_summary["model"].map(
        horizon_results.idxmin()
    )
)

horizon_summary["worst_day"] = (
    horizon_summary["model"].map(
        horizon_results.idxmax()
    )
)

display(horizon_summary.round(4))
# %%

horizon_results.plot(
    figsize=(14, 6),
    marker="o",
    grid=True
)

plt.title("Forecast Error by Prediction Horizon")
plt.xlabel("Forecast Horizon (Days)")
plt.ylabel("WAPE (%)")
plt.xticks(range(1, 16))
plt.legend(title="Model")
plt.tight_layout()
plt.show()

# %%

daily_wape_analysis = granularity_comparison.copy()

daily_wape_analysis["WAPE_reduction_pp"] = (
    daily_wape_analysis["segment_WAPE_pct"]
    - daily_wape_analysis["daily_WAPE_pct"]
)

daily_wape_analysis["WAPE_reduction_pct"] = (
    daily_wape_analysis["WAPE_reduction_pp"]
    / daily_wape_analysis["segment_WAPE_pct"].replace(0, np.nan)
    * 100
)

display(daily_wape_analysis.round(4))
# %%
rf_family_comparison = family_comparison.copy()

total_families = len(rf_family_comparison)

rf_wins = (
    rf_family_comparison["rf_error_reduction"] > 0
).sum()

rf_losses = (
    rf_family_comparison["rf_error_reduction"] < 0
).sum()

rf_ties = (
    rf_family_comparison["rf_error_reduction"] == 0
).sum()

family_win_summary = pd.DataFrame([{
    "total_families": total_families,
    "rf_wins": rf_wins,
    "rf_losses": rf_losses,
    "rf_ties": rf_ties,
    "rf_win_rate_pct": rf_wins / total_families * 100,
    "total_absolute_error_reduction": (
        rf_family_comparison["rf_error_reduction"].sum()
    )
}])

display(family_win_summary.round(4))
# %%
display(
    rf_family_comparison.nlargest(
        5, "rf_error_reduction"
    )[[
        "seasonal_naive",
        "random_forest",
        "rf_error_reduction",
        "rf_gain_pct"
    ]].round(4)
)
# %%

display(
    rf_family_comparison.nsmallest(
        5, "rf_error_reduction"
    )[[
        "seasonal_naive",
        "random_forest",
        "rf_error_reduction",
        "rf_gain_pct"
    ]].round(4)
)
# %%

diagnostic_results = pd.DataFrame([
    {
        "Diagnostic": "Pooled MAE and RMSE by model",
        "Result": "; ".join(
            f"{r.model}: MAE={r.MAE:.4f}, RMSE={r.RMSE:.4f}"
            for r in pooled_metrics.itertuples(index=False)
        )
    },
    {
        "Diagnostic": "Signed bias by model",
        "Result": "; ".join(
            f"{r.model}: {r.bias_pct:+.4f}%"
            for r in pooled_metrics.itertuples(index=False)
        )
    },
    {
        "Diagnostic": "Largest family error contribution",
        "Result": (
            f"{top_family['family']}: "
            f"{top_family['error_contribution_pct']:.4f}%"
        )
    },
    {
        "Diagnostic": "Largest store error contribution",
        "Result": (
            f"Store {top_store['store_nbr']}: "
            f"{top_store['error_contribution_pct']:.4f}%"
        )
    },
    {
        "Diagnostic": "Error by forecast horizon (days 1-15)",
        "Result": "; ".join(
            f"{r.model}: "
            f"Best day {int(r.best_day)} "
            f"({r.best_WAPE_pct:.4f}%), "
            f"Worst day {int(r.worst_day)} "
            f"({r.worst_WAPE_pct:.4f}%)"
            for r in horizon_summary.itertuples(index=False)
        )
    },
    {
        "Diagnostic": "Daily aggregated WAPE",
        "Result": "; ".join(
            f"{r.model}: {r.daily_WAPE_pct:.4f}%"
            for r in daily_wape_analysis.itertuples(index=False)
        )
    },
    {
        "Diagnostic": (
            "Paired family-level RF vs Seasonal Naive improvement"
        ),
        "Result": (
            f"RF wins: {rf_wins}/{total_families} families "
            f"({rf_wins / total_families * 100:.2f}%); "
            f"Losses: {rf_losses}; "
            f"Ties: {rf_ties}; "
            f"Absolute error reduction: "
            f"{rf_family_comparison['rf_error_reduction'].sum():,.2f}"
        )
    }
])

display(diagnostic_results)
# %%
print(diagnostic_results.to_string(index=False))
# %%
from pathlib import Path

reports_path = Path("../reports")
reports_path.mkdir(parents=True, exist_ok=True)

artifacts = {
    "model_diagnostic_results.csv": diagnostic_results,
    "model_pooled_metrics.csv": pooled_metrics,
    "model_horizon_summary.csv": horizon_summary,
    "model_family_win_summary.csv": family_win_summary,
    "model_daily_wape_analysis.csv": daily_wape_analysis
}

for filename, dataframe in artifacts.items():
    dataframe.to_csv(
        reports_path / filename,
        index=False
    )
# %%

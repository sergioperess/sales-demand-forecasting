# %%

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

from pathlib import Path
from IPython.display import display

reports_path = Path("../reports")

pd.set_option("display.float_format", "{:,.4f}".format)
# %%

tuning_results = pd.read_csv(
    reports_path / "hyperparameter_search_results.csv"
)

rf_analysis = tuning_results[
    tuning_results["model"] == "random_forest"
].copy()

best_wape = rf_analysis["mean_WAPE_pct"].min()

tolerance_pp = 0.1

eligible_models = rf_analysis[
    rf_analysis["mean_WAPE_pct"]
    <= best_wape + tolerance_pp
]

selected_rf = eligible_models.loc[
    eligible_models["mean_fit_time"].idxmin()
]

display(selected_rf)

# %%
import subprocess
import sys
from pathlib import Path

script_path = Path("../src/final_holdout.py").resolve()

subprocess.run(
    [sys.executable, str(script_path), "--audit"],
    check=True
)
# %%

# Treinamento final e avaliação no holdout
# Separação temporal
from sklearn.ensemble import RandomForestRegressor

final_rf = RandomForestRegressor(
    n_estimators=30,
    max_depth=16,
    min_samples_leaf=10,
    max_features=0.5,
    max_samples=0.1,
    bootstrap=True,
    random_state=42,
    n_jobs=2
)
# %%
subprocess.run(
    [sys.executable, str(script_path), "--confirm"],
    check=True
)

# %%

# Análise e interpretação dos resultados
# Carregar os resultados finais
holdout_results = pd.read_csv(
    reports_path / "holdout_results.csv"
)

holdout_predictions = pd.read_csv(
    reports_path / "holdout_predictions.csv",
    parse_dates=["date"]
)

display(holdout_results.round(4))
# %%
# Comparar as métricas
holdout_results.set_index("model")[
    "WAPE_pct"
].plot(
    kind="bar",
    figsize=(10, 5),
    rot=0
)

plt.title("Final Holdout - Model Comparison")
plt.ylabel("WAPE (%)")
plt.xlabel("Model")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()
# %%

# Comparar vendas reais e previstas
daily_holdout = (
    holdout_predictions.groupby("date")[
        [
            "sales",
            "random_forest_rf2",
            "seasonal_naive"
        ]
    ].sum()
)

daily_holdout.plot(
    figsize=(14, 6),
    marker="o"
)

plt.title("Actual vs Forecasted Daily Sales")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
# %%
# Comparar validação e teste final

validation_comparison = pd.DataFrame({
    "model": [
        "random_forest_rf2",
        "seasonal_naive"
    ],
    "validation_mean_WAPE_pct": [
        14.546318,
        16.1565
    ]
})

generalization_analysis = validation_comparison.merge(
    holdout_results[["model", "WAPE_pct"]],
    on="model",
    validate="one_to_one"
).rename(columns={
    "WAPE_pct": "holdout_WAPE_pct"
})

generalization_analysis["difference_pp"] = (
    generalization_analysis["holdout_WAPE_pct"]
    - generalization_analysis["validation_mean_WAPE_pct"]
)

generalization_analysis["relative_change_pct"] = (
    generalization_analysis["difference_pp"]
    / generalization_analysis["validation_mean_WAPE_pct"]
    * 100
)

display(generalization_analysis.round(4))


# %%
# Exercício de inteligência comercial
rf = holdout_results.loc[
    holdout_results["model"] == "random_forest_rf2"
].iloc[0]

baseline = holdout_results.loc[
    holdout_results["model"] == "seasonal_naive"
].iloc[0]

commercial_analysis = pd.DataFrame([
    {
        "Indicator": "Random Forest holdout WAPE",
        "Result": rf["WAPE_pct"],
        "Unit": "%"
    },
    {
        "Indicator": "Seasonal Naive holdout WAPE",
        "Result": baseline["WAPE_pct"],
        "Unit": "%"
    },
    {
        "Indicator": "Gain vs baseline",
        "Result": rf["gain_vs_baseline_pct"],
        "Unit": "%"
    },
    {
        "Indicator": "Final MAE",
        "Result": rf["MAE"],
        "Unit": "Sales units"
    },
    {
        "Indicator": "Final RMSE",
        "Result": rf["RMSE"],
        "Unit": "Sales units"
    },
    {
        "Indicator": "Final signed bias",
        "Result": rf["bias_pct"],
        "Unit": "%"
    },
    {
        "Indicator": "Training time",
        "Result": rf["training_time_sec"] / 60,
        "Unit": "Minutes"
    },
    {
        "Indicator": "Forecasted records",
        "Result": rf["records"],
        "Unit": "Records"
    }
])

display(commercial_analysis.round(4))
# %%

# Exportar os resultados
artifacts = {
    "holdout_commercial_analysis.csv":
        commercial_analysis,

    "holdout_generalization_analysis.csv":
        generalization_analysis,

    "holdout_daily_predictions.csv":
        daily_holdout.reset_index()
}

for filename, dataframe in artifacts.items():
    dataframe.to_csv(
        reports_path / filename,
        index=False
    )

    print(f"Saved: {filename}")
# %%

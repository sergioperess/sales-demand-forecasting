# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

from pathlib import Path
from IPython.display import display

from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
# %%

df = pd.read_csv(
    "../data/processed/train_features.csv",
    parse_dates=["date"]
)

df = df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

HORIZON = 15
N_FOLDS = 3

holdout_start = pd.Timestamp("2017-08-01")

df_dev = df[
    df["date"] < holdout_start
].copy()

display(df_dev.head())
# %%

categorical_features = [
    "store_nbr",
    "family",
    "day_of_week",
    "month"
]

numeric_features = [
    "sales_lag_15",
    "sales_lag_28",
    "sales_roll_mean_7_shift15",
    "sales_roll_std_7_shift15"
]

features = categorical_features + numeric_features

target = "sales"

assert all(col in df_dev.columns for col in features)
assert not df_dev.duplicated(
    ["date", "store_nbr", "family"]
).any()

assert df_dev[target].notna().all()
assert (df_dev[target] >= 0).all()

# %%

# Criação do pré-processador
numeric_pipeline = Pipeline([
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
        "numeric",
        numeric_pipeline,
        numeric_features
    ),
    (
        "categorical",
        categorical_pipeline,
        categorical_features
    )
])
# %%

# Criação dos modelos
# Regressão Linear
def build_linear():

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", LinearRegression())
    ])

# Random Forest
def build_random_forest():

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", RandomForestRegressor(
            n_estimators=30,
            max_depth=12,
            min_samples_leaf=20,
            max_features=0.7,
            max_samples=0.2,
            bootstrap=True,
            random_state=42,
            n_jobs=2
        ))
    ])
    
# XGBoost
def build_xgboost():

    return Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", XGBRegressor(
            objective="reg:squarederror",
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0,
            reg_lambda=1,
            tree_method="hist",
            random_state=42,
            n_jobs=2
        ))
    ])
    
model_builders = {
    "linear_history": build_linear,
    "random_forest": build_random_forest,
    "xgboost": build_xgboost
}
# %%

# Atualização da Seasonal Naive
def seasonal_naive(train, validation):

    origin = validation["date"].min() - pd.Timedelta(
        days=1
    )

    forecast = validation[
        ["date", "store_nbr", "family"]
    ].copy()

    horizon_day = (
        forecast["date"] - origin
    ).dt.days

    offset = (7 - horizon_day) % 7

    forecast["source_date"] = (
        origin - pd.to_timedelta(offset, unit="D")
    )

    history = train[
        ["date", "store_nbr", "family", "sales"]
    ].rename(columns={
        "date": "source_date",
        "sales": "prediction"
    })

    forecast = forecast.merge(
        history,
        on=["source_date", "store_nbr", "family"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    fallback_mask = forecast["prediction"].isna()

    segment_median = (
        train.groupby(["store_nbr", "family"])["sales"]
        .median()
        .rename("segment_median")
        .reset_index()
    )

    forecast = forecast.merge(
        segment_median,
        on=["store_nbr", "family"],
        how="left",
        sort=False,
        validate="many_to_one"
    )

    forecast["prediction"] = (
        forecast["prediction"]
        .fillna(forecast["segment_median"])
        .fillna(train["sales"].median())
    )

    assert len(forecast) == len(validation)

    assert forecast["source_date"].le(origin).all()

    return (
        forecast["prediction"].to_numpy(),
        int(fallback_mask.sum())
    )
# %%

# Função de avaliação dos modelos
def evaluate_model(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    assert y_true.shape == y_pred.shape

    absolute_error = np.abs(y_true - y_pred)

    denominator = np.abs(y_true).sum()

    wape = (
        absolute_error.sum() / denominator * 100
        if denominator > 0
        else np.nan
    )

    return {
        "MAE": mean_absolute_error(y_true, y_pred),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "WAPE_pct": wape,

        "R2": r2_score(y_true, y_pred),

        "absolute_error_sum": absolute_error.sum(),

        "actual_sales_sum": denominator,

        "records": len(y_true)
    }
# %%

# Criação das janelas temporais
folds = []

for fold in range(N_FOLDS):

    val_start = holdout_start - pd.Timedelta(
        days=HORIZON * (N_FOLDS - fold)
    )

    val_end = val_start + pd.Timedelta(
        days=HORIZON - 1
    )

    folds.append({
        "fold": fold + 1,
        "validation_start": val_start,
        "validation_end": val_end
    })

display(pd.DataFrame(folds))
# %%

# Função principal de Backtesting

def run_backtest(df, folds, model_builders):

    results = []
    predictions_list = []

    for fold_info in folds:

        fold = fold_info["fold"]
        val_start = fold_info["validation_start"]
        val_end = fold_info["validation_end"]

        train = df[
            df["date"] < val_start
        ].copy()

        validation = df[
            df["date"].between(val_start, val_end)
        ].copy()

        assert not train.empty
        assert not validation.empty

        assert (
            train["date"].max()
            < validation["date"].min()
        )

        assert validation["date"].max() < holdout_start

        assert validation["date"].nunique() == HORIZON

        X_train = train[features]
        y_train = train[target]

        X_val = validation[features]
        y_val = validation[target]

        print(f"\n{'=' * 50}")
        print(f"Fold {fold}")
        print(f"Training records: {len(train):,}")
        print(f"Validation records: {len(validation):,}")
        print(f"{val_start.date()} to {val_end.date()}")
        print(f"{'=' * 50}")

        def register_result(
            model_name,
            y_pred_raw,
            training_time,
            fallback_rows=0
        ):

            y_pred_raw = np.asarray(y_pred_raw)

            # Business constraint
            y_pred = np.maximum(y_pred_raw, 0)

            metrics = evaluate_model(y_val, y_pred)

            results.append({
                "fold": fold,
                "model": model_name,
                "validation_start": val_start,
                "validation_end": val_end,
                **metrics,
                "training_time_sec": training_time,
                "negative_predictions": (
                    y_pred_raw < 0
                ).sum(),
                "negative_predictions_pct": (
                    y_pred_raw < 0
                ).mean() * 100,
                "fallback_rows": fallback_rows
            })

            prediction_df = validation[[
                "date",
                "store_nbr",
                "family",
                "sales"
            ]].copy()

            prediction_df["fold"] = fold
            prediction_df["model"] = model_name
            prediction_df["prediction_raw"] = y_pred_raw
            prediction_df["prediction"] = y_pred

            prediction_df["absolute_error"] = np.abs(
                prediction_df["sales"] - y_pred
            )

            predictions_list.append(prediction_df)

            print(
                f"{model_name}: "
                f"WAPE = {metrics['WAPE_pct']:.4f}% | "
                f"Training = {training_time:.2f}s"
            )

        # Seasonal Naive
        y_pred_naive, fallback_rows = seasonal_naive(
            train,
            validation
        )

        register_result(
            "seasonal_naive",
            y_pred_naive,
            training_time=0,
            fallback_rows=fallback_rows
        )

        # Machine Learning models
        for model_name, builder in model_builders.items():

            model = builder()

            start = time.perf_counter()

            model.fit(X_train, y_train)

            training_time = time.perf_counter() - start

            y_pred = model.predict(X_val)

            register_result(
                model_name,
                y_pred,
                training_time
            )

            del model

    return (
        pd.DataFrame(results),
        pd.concat(predictions_list, ignore_index=True)
    )
# %%

# Executar o Backtesting
start = time.perf_counter()

backtest_results, backtest_predictions = run_backtest(
    df_dev,
    folds,
    model_builders
)

total_time = time.perf_counter() - start

print(f"\nTotal time: {total_time / 60:.2f} minutes")

display(backtest_results.round(4))
# %%

# Consolidação dos resultados
backtest_summary = (
    backtest_results.groupby("model")
    .agg(
        folds=("fold", "nunique"),

        mean_MAE=("MAE", "mean"),

        mean_RMSE=("RMSE", "mean"),

        mean_WAPE_pct=("WAPE_pct", "mean"),

        std_WAPE_pct=("WAPE_pct", "std"),

        best_WAPE_pct=("WAPE_pct", "min"),

        worst_WAPE_pct=("WAPE_pct", "max"),

        mean_R2=("R2", "mean"),

        total_training_time_sec=(
            "training_time_sec", "sum"
        ),

        total_absolute_error=(
            "absolute_error_sum", "sum"
        ),

        total_actual_sales=(
            "actual_sales_sum", "sum"
        )
    )
    .reset_index()
)
# %%

# Cálculo do WAPE agregado
backtest_summary["pooled_WAPE_pct"] = (
    backtest_summary["total_absolute_error"]
    / backtest_summary["total_actual_sales"].replace(
        0, np.nan
    ) * 100
)
# %%

baseline_wape = backtest_summary.loc[
    backtest_summary["model"] == "seasonal_naive",
    "mean_WAPE_pct"
].iloc[0]

backtest_summary["gain_vs_baseline_pct"] = (
    (
        baseline_wape
        - backtest_summary["mean_WAPE_pct"]
    )
    / baseline_wape * 100
)

backtest_summary = (
    backtest_summary
    .sort_values("mean_WAPE_pct")
    .reset_index(drop=True)
)

display(backtest_summary.round(4))
# %%

# Comparação visual entre os modelos
# WAPE por fold
wape_by_fold = backtest_results.pivot(
    index="fold",
    columns="model",
    values="WAPE_pct"
)

display(wape_by_fold.round(4))

wape_by_fold.plot(
    kind="line",
    marker="o",
    figsize=(12, 6)
)

plt.title("Model Performance Across Temporal Folds")
plt.xlabel("Fold")
plt.ylabel("WAPE (%)")
plt.xticks(wape_by_fold.index)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
# %%

# Desempenho médio e estabilidade
plt.figure(figsize=(12, 6))

plt.barh(
    backtest_summary["model"],
    backtest_summary["mean_WAPE_pct"],
    xerr=backtest_summary["std_WAPE_pct"],
    capsize=5
)

plt.axvline(
    baseline_wape,
    linestyle="--",
    color="red",
    label="Seasonal Naive"
)

plt.gca().invert_yaxis()
plt.xlabel("Mean WAPE (%)")
plt.title("Backtesting Performance and Stability")
plt.legend()
plt.tight_layout()
plt.show()
# %%

best_model = backtest_summary.loc[
    backtest_summary["mean_WAPE_pct"].idxmin()
]

most_stable = backtest_summary.loc[
    backtest_summary["std_WAPE_pct"].idxmin()
]

best_worst_case = backtest_summary.loc[
    backtest_summary["worst_WAPE_pct"].idxmin()
]

best_pooled = backtest_summary.loc[
    backtest_summary["pooled_WAPE_pct"].idxmin()
]

backtest_analysis = pd.DataFrame([
    {
        "Indicator": "Best Mean WAPE",
        "Model": best_model["model"],
        "Value": best_model["mean_WAPE_pct"]
    },
    {
        "Indicator": "Most Stable Model",
        "Model": most_stable["model"],
        "Value": most_stable["std_WAPE_pct"]
    },
    {
        "Indicator": "Best Worst-Case Performance",
        "Model": best_worst_case["model"],
        "Value": best_worst_case["worst_WAPE_pct"]
    },
    {
        "Indicator": "Best Pooled WAPE",
        "Model": best_pooled["model"],
        "Value": best_pooled["pooled_WAPE_pct"]
    }
])

display(backtest_analysis.round(4))
# %%
baseline_by_fold = (
    backtest_results[
        backtest_results["model"] == "seasonal_naive"
    ][["fold", "WAPE_pct"]]
    .rename(columns={
        "WAPE_pct": "baseline_WAPE_pct"
    })
)

fold_comparison = backtest_results.merge(
    baseline_by_fold,
    on="fold",
    validate="many_to_one"
)

fold_comparison["beat_baseline"] = (
    fold_comparison["WAPE_pct"]
    < fold_comparison["baseline_WAPE_pct"]
)

wins = (
    fold_comparison.groupby("model")
    .agg(
        folds=("fold", "count"),
        baseline_wins=("beat_baseline", "sum")
    )
    .reset_index()
)

wins["win_rate_pct"] = (
    wins["baseline_wins"] / wins["folds"] * 100
)

display(wins)
# %%

reports_path = Path("../reports")

reports_path.mkdir(
    parents=True,
    exist_ok=True
)

artifacts = {
    "backtest_folds.csv": backtest_results,
    "backtest_summary.csv": backtest_summary,
    "backtest_predictions.csv": backtest_predictions,
    "backtest_analysis.csv": backtest_analysis,
    "backtest_baseline_wins.csv": wins
}

for filename, dataframe in artifacts.items():

    path = reports_path / filename

    dataframe.to_csv(path, index=False)

    print(
        f"{filename}: "
        f"{path.stat().st_size / 1024:.2f} KB"
    )
# %%

display(wape_by_fold.round(4))

display(backtest_summary[[
    "model",
    "mean_WAPE_pct",
    "std_WAPE_pct",
    "worst_WAPE_pct",
    "pooled_WAPE_pct",
    "gain_vs_baseline_pct",
    "total_training_time_sec"
]].round(4))

display(backtest_analysis.round(4))

display(wins)
# %%

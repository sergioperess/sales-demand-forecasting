# %%

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time
import json

from pathlib import Path
from IPython.display import display

from sklearn.base import clone
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    ParameterGrid
)
from sklearn.metrics import make_scorer
from sklearn.ensemble import RandomForestRegressor

from xgboost import XGBRegressor
# %%

df = pd.read_csv(
    "../data/processed/train_features.csv",
    parse_dates=["date"]
)

df = df.sort_values(
    ["date", "store_nbr", "family"]
).reset_index(drop=True)

display(df.head())
# %%

HORIZON = 15
N_FOLDS = 3

holdout_start = pd.Timestamp("2017-08-01")

df_dev = df[
    df["date"] < holdout_start
].copy().reset_index(drop=True)

cv_splits = []
fold_summary = []

for fold in range(N_FOLDS):

    val_start = holdout_start - pd.Timedelta(
        days=HORIZON * (N_FOLDS - fold)
    )

    val_end = val_start + pd.Timedelta(
        days=HORIZON - 1
    )

    train_idx = np.flatnonzero(
        df_dev["date"] < val_start
    )

    val_idx = np.flatnonzero(
        df_dev["date"].between(val_start, val_end)
    )

    assert len(train_idx) > 0
    assert len(val_idx) > 0

    cv_splits.append((train_idx, val_idx))

    fold_summary.append({
        "fold": fold + 1,
        "train_end": df_dev.iloc[train_idx]["date"].max(),
        "validation_start": val_start,
        "validation_end": val_end,
        "train_records": len(train_idx),
        "validation_records": len(val_idx),
        "validation_days": (
            df_dev.iloc[val_idx]["date"].nunique()
        )
    })

display(pd.DataFrame(fold_summary))
# %%

def wape_score(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.maximum(
        np.asarray(y_pred), 0
    )

    denominator = np.abs(y_true).sum()

    if denominator == 0:
        raise ValueError("WAPE is undefined")

    return (
        np.abs(y_true - y_pred).sum()
        / denominator * 100
    )

wape_scorer = make_scorer(
    wape_score,
    greater_is_better=False
)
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

X_dev = df_dev[features].copy()
y_dev = df_dev["sales"].copy()
# %%

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(
        strategy="most_frequent"
    )),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        dtype=np.float32
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline,
     categorical_features)
])
# %%

# Grid Search
param_grid = {
    "model__max_depth": [8, 12, 16],
    "model__min_samples_leaf": [10, 20, 40],
    "model__n_estimators": [30, 50, 80]
}

combinations = list(ParameterGrid(param_grid))

print("Configurations:", len(combinations))
print("Total fits:", len(combinations) * N_FOLDS)

display(pd.DataFrame(combinations).head(10))
# %%

# Random Search
# Random Forest
rf_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", RandomForestRegressor(
        random_state=42,
        bootstrap=True,
        n_jobs=2
    ))
])

rf_param_dist = {
    "model__n_estimators": [20, 30, 50],
    "model__max_depth": [8, 12, 16],
    "model__min_samples_leaf": [10, 20, 40],
    "model__max_features": [0.5, 0.7, 1.0],
    "model__max_samples": [0.1, 0.2]
}

rf_search = RandomizedSearchCV(
    estimator=rf_pipeline,
    param_distributions=rf_param_dist,
    n_iter=3,
    scoring=wape_scorer,
    cv=cv_splits,
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=False,
    error_score="raise"
)

start = time.perf_counter()

rf_search.fit(X_dev, y_dev)

rf_search_time = time.perf_counter() - start

print("Best parameters:", rf_search.best_params_)
print("Best mean WAPE:", -rf_search.best_score_)
print("Search time:", rf_search_time)
# %%

rf_tuning_results = pd.DataFrame(
    rf_search.cv_results_
)

rf_tuning_results["mean_WAPE_pct"] = (
    -rf_tuning_results["mean_test_score"]
)

rf_tuning_results["std_WAPE_pct"] = (
    rf_tuning_results["std_test_score"]
)

display(
    rf_tuning_results[[
        "params",
        "mean_WAPE_pct",
        "std_WAPE_pct",
        "mean_fit_time",
        "rank_test_score"
    ]].sort_values("mean_WAPE_pct")
)
# %%

# XGBoost
xgb_pipeline = Pipeline([
    ("preprocessor", clone(preprocessor)),
    ("model", XGBRegressor(
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    ))
])

xgb_param_dist = {
    "model__n_estimators": [50, 100, 150],
    "model__learning_rate": [0.03, 0.05, 0.1],
    "model__max_depth": [3, 5, 7],
    "model__min_child_weight": [5, 10, 20],
    "model__subsample": [0.7, 0.8, 1.0],
    "model__colsample_bytree": [0.7, 0.8, 1.0],
    "model__reg_lambda": [1, 5, 10]
}

xgb_search = RandomizedSearchCV(
    estimator=xgb_pipeline,
    param_distributions=xgb_param_dist,
    n_iter=2,
    scoring=wape_scorer,
    cv=cv_splits,
    random_state=42,
    n_jobs=1,
    verbose=2,
    refit=False,
    error_score="raise"
)

start = time.perf_counter()

xgb_search.fit(X_dev, y_dev)

xgb_search_time = time.perf_counter() - start

print("Best parameters:", xgb_search.best_params_)
print("Best mean WAPE:", -xgb_search.best_score_)
print("Search time:", xgb_search_time)
# %%

# Consolidação dos experimentos
def summarize_search(search, model_name):

    results = pd.DataFrame(search.cv_results_)

    results["model"] = model_name

    results["mean_WAPE_pct"] = (
        -results["mean_test_score"]
    )

    results["std_WAPE_pct"] = (
        results["std_test_score"]
    )

    for fold in range(N_FOLDS):

        results[f"fold_{fold+1}_WAPE_pct"] = (
            -results[f"split{fold}_test_score"]
        )

    columns = [
        "model",
        "params",
        "mean_WAPE_pct",
        "std_WAPE_pct",
        "mean_fit_time",
        "rank_test_score"
    ] + [
        f"fold_{i+1}_WAPE_pct"
        for i in range(N_FOLDS)
    ]

    return results[columns]


tuning_results = pd.concat([
    summarize_search(rf_search, "random_forest"),
    summarize_search(xgb_search, "xgboost")
], ignore_index=True)

tuning_results = tuning_results.sort_values(
    "mean_WAPE_pct"
).reset_index(drop=True)

display(tuning_results.round(4))

# %%

plot_data = tuning_results.copy()

plot_data["experiment"] = (
    plot_data["model"]
    + "_"
    + plot_data["rank_test_score"].astype(str)
)

plt.figure(figsize=(12, 6))

plt.barh(
    plot_data["experiment"],
    plot_data["mean_WAPE_pct"],
    xerr=plot_data["std_WAPE_pct"],
    capsize=4
)

plt.gca().invert_yaxis()
plt.xlabel("Mean WAPE (%)")
plt.title("Hyperparameter Search Results")
plt.tight_layout()
plt.show()
# %%

from sklearn.model_selection import cross_validate

def evaluate_reference(pipeline, original_params):

    reference = clone(pipeline).set_params(
        **original_params
    )

    scores = cross_validate(
        reference,
        X_dev,
        y_dev,
        cv=cv_splits,
        scoring=wape_scorer,
        n_jobs=1,
        error_score="raise"
    )

    return {
        "mean_WAPE_pct": -scores["test_score"].mean(),
        "std_WAPE_pct": scores["test_score"].std(),
        "fold_WAPE_pct": -scores["test_score"]
    }
# %%

reports_path = Path("../reports")
reports_path.mkdir(parents=True, exist_ok=True)

tuning_results.to_csv(
    reports_path / "hyperparameter_search_results.csv",
    index=False
)

best_parameters = {
    "random_forest": {
        "params": rf_search.best_params_,
        "mean_WAPE_pct": float(-rf_search.best_score_),
        "search_time_sec": rf_search_time
    },
    "xgboost": {
        "params": xgb_search.best_params_,
        "mean_WAPE_pct": float(-xgb_search.best_score_),
        "search_time_sec": xgb_search_time
    }
}

with open(
    reports_path / "hyperparameter_best_params.json",
    "w"
) as file:

    json.dump(
        best_parameters,
        file,
        indent=4,
        default=str
    )
# %%

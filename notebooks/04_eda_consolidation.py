# %%
import pandas as pd
import numpy as np
from pathlib import Path
from IPython.display import display

# %%

df = pd.read_csv(
    "../data/processed/train_clean.csv",
    parse_dates=["date"]
)

df = df.sort_values(
    ["store_nbr", "family", "date"]
)
# %%
cutoff = pd.Timestamp("2017-08-01")

df_dev = df[df["date"] < cutoff].copy()

df_holdout = df[df["date"] >= cutoff].copy()
# %%

assert not df_dev.empty
assert not df_holdout.empty

assert (
    df_dev["date"].max()
    < df_holdout["date"].min()
)
# %%

temporal_split = pd.DataFrame({
    "Development": {
        "initial_date": df_dev["date"].min(),
        "final_date": df_dev["date"].max(),
        "total_records": len(df_dev),
        "observed_days": df_dev["date"].nunique()
    },
    "Holdout": {
        "initial_date": df_holdout["date"].min(),
        "final_date": df_holdout["date"].max(),
        "total_records": len(df_holdout),
        "observed_days": df_holdout["date"].nunique()
    }
})

display(temporal_split)

# %%

# Transformar descobertas em hipóteses
hypotheses = pd.DataFrame([
    {
        "finding": "Increasing average daily sales",
        "evidence": "122.28% growth from 2013 to partial 2017",
        "hypothesis": "Time-related features may improve forecasts",
        "candidate_model": "Linear Regression",
        "validation": "Temporal validation",
        "limitation": "2017 is a partial year"
    }
])

display(hypotheses)
# %%

# Auditoria de potenciais features
feature_audit = pd.DataFrame({
    "feature": [
        "store_nbr",
        "family",
        "day_of_week",
        "month",
        "onpromotion",
        "sales",
        "sales_lag_7",
        "sales_rolling_mean_7",
        "future_sales"
    ],
    "available_at_prediction": [
        "Yes",
        "Yes",
        "Yes",
        "Yes",
        "Conditional",
        "No",
        "Conditional",
        "Conditional",
        "No"
    ]
})

display(feature_audit)

feature_audit["reason"] = ""
feature_audit["leakage_risk"] = ""
feature_audit["decision"] = ""
# %%

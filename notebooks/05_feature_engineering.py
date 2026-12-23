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

df = df.sort_values(
    keys + ["date"]
).reset_index(drop=True)
# %%

## separação temporal com corte em 01/08/2017
cutoff = pd.Timestamp("2017-08-01")

df_dev = df[df["date"] < cutoff].copy()

df_holdout = df[df["date"] >= cutoff].copy()

assert not df_dev.empty
assert not df_holdout.empty

assert df_dev["date"].max() < df_holdout["date"].min()

assert not df_dev.duplicated(
    keys + ["date"]
).any()
# %%

development_summary = pd.DataFrame({
    "Indicator": [
        "Total stores",
        "Total product families",
        "Store-family combinations",
        "Total records"
    ],
    "Value": [
        df_dev["store_nbr"].nunique(),
        df_dev["family"].nunique(),
        df_dev[["store_nbr", "family"]].drop_duplicates().shape[0],
        len(df_dev)
    ]
})

display(development_summary)

# %%

## verifica se todas as combinações possíveis de loja e família estão presentes
expected_combinations = (
    df_dev["store_nbr"].nunique()
    * df_dev["family"].nunique()
)

actual_combinations = (
    df_dev[["store_nbr", "family"]]
    .drop_duplicates()
    .shape[0]
)

coverage = actual_combinations / expected_combinations * 100

print(f"Expected combinations: {expected_combinations}")
print(f"Actual combinations: {actual_combinations}")
print(f"Coverage: {coverage:.2f}%")
# %%

# Calendar Features
df_features = df_dev.copy()

df_features["year"] = df_features["date"].dt.year

df_features["month"] = df_features["date"].dt.month

df_features["day_of_week"] = (
    df_features["date"].dt.day_of_week
)

df_features["day_of_month"] = (
    df_features["date"].dt.day
)

df_features["is_weekend"] = (
    df_features["day_of_week"] >= 5
).astype(int)

df_features["time_idx"] = (
    df_features["date"] - pd.Timestamp("2013-01-01")
).dt.days

df_features["quarter"] = (
    df_features["date"].dt.quarter
)

df_features["week_of_year"] = (
    df_features["date"].dt.isocalendar().week
).astype(int)

df_features["month_start"] = (
    df_features["date"].dt.is_month_start
)

df_features["month_end"] = (
    df_features["date"].dt.is_month_end
)
# %%

calendar_features = [
    "year",
    "month",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "time_idx",
    "quarter",
    "week_of_year",
    "month_start",
    "month_end"    
]

display(
    df_features[
        ["date"] + calendar_features
    ].head(10)
)
# %%

# Lags e Rolling Features   
segment = df_features[
    (df_features["store_nbr"] == 1)
    & (df_features["family"] == "GROCERY I")
].copy()

segment_sales = (
    segment.set_index("date")["sales"]
    .sort_index()
    .asfreq("D")
)
# %%

# Criação dos lags
segment_features = pd.DataFrame({
    "sales": segment_sales
})

for lag in [1, 7, 15, 28]:

    segment_features[f"sales_lag_{lag}"] = (
        segment_sales.shift(lag)
    )

display(segment_features.head(35))

# %%

# Criação das Rolling Features
segment_features["rolling_mean_7_shift1"] = (
    segment_sales
    .shift(1)
    .rolling(7, min_periods=7)
    .mean()
)
# %%

# disponibilidade temporal para o horizonte de 15 dias
segment_features["rolling_mean_7_shift15"] = (
    segment_sales
    .shift(15)
    .rolling(7, min_periods=7)
    .mean()
)

segment_features["rolling_std_7_shift15"] = (
    segment_sales
    .shift(15)
    .rolling(7, min_periods=7)
    .std()
)
# %%

segment_features[
    [
        "sales",
        "sales_lag_7",
        "rolling_mean_7_shift1",
        "rolling_mean_7_shift15"
    ]
].tail(90).plot(
    figsize=(15, 6),
    title="Historical Sales Features",
    grid=True
)

plt.ylabel("Sales")
plt.show()
# %%

# função que trabalha com cada série de maneira independente
# Para garantir que as vendas de uma loja ou família não sejam utilizadas acidentalmente como histórico de outra.
# A função realiza quatro operações fundamentais: ordena os registros,
# regulariza o calendário, calcula os atributos históricos e retorna somente as linhas originalmente observadas
def historical_features(group):

    group = group.sort_values("date").copy()

    sales = (
        group.set_index("date")["sales"]
        .asfreq("D")
    )

    for lag in [1, 7, 15, 28]:

        group[f"sales_lag_{lag}"] = (
            sales.shift(lag)
            .reindex(group["date"])
            .to_numpy()
        )

    history = (
        sales.shift(15)
        .rolling(7, min_periods=7)
    )

    group["sales_roll_mean_7_shift15"] = (
        history.mean()
        .reindex(group["date"])
        .to_numpy()
    )

    group["sales_roll_std_7_shift15"] = (
        history.std()
        .reindex(group["date"])
        .to_numpy()
    )

    return group
# %%

groups = df_features.groupby(
    ["store_nbr", "family"],
    sort=False
)

df_model = pd.concat(
    [
        historical_features(group)
        for _, group in groups
    ],
    ignore_index=True
)
# %%

# Auditoria e validação das features
# Validação estrutural
assert len(df_model) == len(df_dev)

assert not df_model.duplicated(
    ["date", "store_nbr", "family"]
).any()

assert df_model["date"].max() < cutoff

print("Structural validation: PASSED")
# %%

# Relatório de qualidade
feature_columns = [
    col for col in df_model.columns
    if col.startswith("sales_lag_")
    or col.startswith("sales_roll_")
]

feature_quality = pd.DataFrame({
    "dtype": df_model[feature_columns].dtypes,
    "missing_count": (
        df_model[feature_columns].isna().sum()
    ),
    "missing_pct": (
        df_model[feature_columns].isna().mean() * 100
    ),
    "unique_values": (
        df_model[feature_columns].nunique()
    ),
    "mean": df_model[feature_columns].mean(),
    "std": df_model[feature_columns].std()
})

display(feature_quality.round(4))
# %%

# Validação manual do lag 15
sample = df_model[
    (df_model["store_nbr"] == 1)
    & (df_model["family"] == "GROCERY I")
].dropna(subset=["sales_lag_15"]).iloc[0]

historical_date = (
    sample["date"] - pd.Timedelta(days=15)
)

historical_sales = df_dev.loc[
    (df_dev["store_nbr"] == sample["store_nbr"])
    & (df_dev["family"] == sample["family"])
    & (df_dev["date"] == historical_date),
    "sales"
].iloc[0]

print("Target date:", sample["date"])
print("Historical date:", historical_date)
print("Lag 15:", sample["sales_lag_15"])
print("Real historical sales:", historical_sales)

assert np.isclose(
    sample["sales_lag_15"],
    historical_sales
)
# %%

# Seleção inicial das variáveis candidatas
candidate_features = [
    "store_nbr",
    "family",
    "year",
    "month",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "time_idx",
    "sales_lag_15",
    "sales_lag_28",
    "sales_roll_mean_7_shift15",
    "sales_roll_std_7_shift15"
]

target = "sales"

assert target not in candidate_features
# %%

Path("../reports").mkdir(
    parents=True,
    exist_ok=True
)

feature_quality.to_csv(
    "../reports/feature_quality.csv"
)

df_model.to_csv(
    "../data/processed/train_features.csv",
    index=False
)
# %%

# Business keys
keys = ["store_nbr", "family", "date"]

# 1. Original versus output row count
original_count = len(df_dev)
output_count = len(df_model)

row_count_pass = original_count == output_count

# 2. Unique store/family/date keys
duplicate_keys = df_model.duplicated(keys).sum()

# 3. Missing percentage by feature
missing_pct = (
    df_model[candidate_features].isna().mean() * 100
)

missing_result = "; ".join(
    f"{feature}: {value:.2f}%"
    for feature, value in missing_pct.items()
)

# 4 e 5. Historical date and cross-series validation
lag_checks = []

for lag in [1, 7, 15, 28]:

    lag_col = f"sales_lag_{lag}"

    reference = df_dev[keys + ["sales"]].copy()

    reference["date"] += pd.Timedelta(days=lag)

    reference = reference.rename(
        columns={"sales": "expected_sales"}
    )

    audit = df_model[keys + [lag_col]].merge(
        reference,
        on=keys,
        how="left",
        validate="one_to_one"
    )

    matches = np.isclose(
        audit[lag_col],
        audit["expected_sales"],
        equal_nan=True
    )

    lag_checks.append({
        "lag": lag,
        "checked_rows": len(audit),
        "mismatches": int((~matches).sum())
    })

lag_validation = pd.DataFrame(lag_checks)

total_mismatches = lag_validation["mismatches"].sum()

# 6. Fixed-origin candidate list
safe_features = {
    "store_nbr",
    "family",
    "year",
    "month",
    "day_of_week",
    "day_of_month",
    "is_weekend",
    "time_idx",
    "quarter",
    "week_of_year",
    "is_month_start",
    "is_month_end",
    "sales_lag_15",
    "sales_lag_28",
    "sales_roll_mean_7_shift15",
    "sales_roll_std_7_shift15"
}

unsafe_selected = set(candidate_features) - safe_features

safe_candidates_pass = len(unsafe_selected) == 0

# Final validation table
validation_results = pd.DataFrame({
    "Check": [
        "Original versus output row count",
        "Unique store/family/date keys",
        "Missing percentage by feature",
        "Manual comparison to exact historical date",
        "Cross-series isolation",
        "Fixed-origin candidate list excludes unsafe inputs"
    ],
    "Result": [
        f"{'PASS' if row_count_pass else 'FAIL'} - "
        f"Original: {original_count:,}; Output: {output_count:,}",

        f"{'PASS' if duplicate_keys == 0 else 'FAIL'} - "
        f"{duplicate_keys:,} duplicate keys",

        missing_result,

        f"{'PASS' if total_mismatches == 0 else 'FAIL'} - "
        f"Automated exact-date comparison: "
        f"{total_mismatches:,} lag mismatches",

        f"{'PASS' if total_mismatches == 0 else 'FAIL'} - "
        "Lag values validated within store/family keys",

        "PASS - No unsafe inputs selected"
        if safe_candidates_pass
        else f"REVIEW - {sorted(unsafe_selected)}"
    ]
})

pd.set_option("display.max_colwidth", None)

display(validation_results)
# %%

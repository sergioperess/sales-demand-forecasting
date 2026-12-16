# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %%
df = pd.read_csv(
    "../data/raw/train.csv",
    parse_dates=["date"]
)

df_clean = df.copy()
# %%
# Linhas e colunas
df.shape

# %%
# Consumo de memória e tipos e dados
df.info(memory_usage="deep")

# %%
# valores ausentes
df.isna().sum()
df.isna().mean() * 100

# %%

# Tipos de dados
df.dtypes
df.info()

# %%

# Vrificando valores nulos
quality_report = pd.DataFrame({
    "data_type": df.dtypes.astype(str),
    "null_count": df.isna().sum(),
    "null_pct": df.isna().mean() * 100,
    "unique_values": df.nunique()
})

quality_report

# %%

# Verificano valores duplicados
key = ["date", "store_nbr", "family"]

print(df.duplicated().sum())

print(df["id"].duplicated().sum())

print(df.duplicated(subset=key).sum())

conflicts = df[df.duplicated(
    subset=key,
    keep=False
)]

conflicts.head(10)
# %%

negative_sales = df[df["sales"] < 0]

negative_promotions = df[
    df["onpromotion"] < 0
]

dates = pd.to_datetime(df["date"], errors="coerce")

invalid_dates = df[dates.isna()]

invalid_period = df[
    (dates < "2013-01-01") |
    (dates > "2017-08-15")
]


invalid_stores = df[
    ~df["store_nbr"].isin(range(1, 55))
]

invalid_families = df[
    df["family"].isna() |
    df["family"].str.strip().eq("")
]

business_validation = pd.DataFrame({
    "validation": [
        "Negative sales",
        "Negative promotions",
        "Invalid or missing dates",
        "Dates outside expected period",
        "Invalid stores",
        "Empty product families"
    ],
    "invalid_records": [
        len(negative_sales),
        len(negative_promotions),
        len(invalid_dates),
        len(invalid_period),
        len(invalid_stores),
        len(invalid_families)
    ]
})

business_validation["invalid_pct"] = (
    business_validation["invalid_records"] / len(df) * 100
)

business_validation["status"] = (
    business_validation["invalid_records"]
    .eq(0)
    .map({True: "PASS", False: "FAIL"})
)

business_validation
# %%

df["sales"].describe().map("{:,.2f}".format)


# %%

# IQR Global
q1 = df["sales"].quantile(0.25)
q3 = df["sales"].quantile(0.75)

iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

outliers = df[
    (df["sales"] < lower) |
    (df["sales"] > upper)
]

print("Total:", len(outliers))
print("%:", len(outliers) / len(df) * 100)
# %%

#  IQR por família
grouped = df.groupby("family")["sales"]

limits = grouped.quantile(
    [0.25, 0.75]
).unstack()

limits.columns = ["q1", "q3"]

limits["iqr"] = limits["q3"] - limits["q1"]

limits["upper"] = (
    limits["q3"] + 1.5 * limits["iqr"]
)

limits["lower"] = (
    limits["q1"] - 1.5 * limits["iqr"]
)

limits

# %%

df_analysis = df.merge(
    limits.reset_index(),
    on="family",
    how="left",
    validate="many_to_one"
)

df_analysis.head()

# %%

# Identificar os outliers por família
df_analysis["outlier_family"] = (
    (df_analysis["sales"] < df_analysis["lower"]) |
    (df_analysis["sales"] > df_analysis["upper"])
)
# %%

outliers_family = df_analysis[
    df_analysis["outlier_family"]
]

print("Total:", len(outliers_family))

print(
    "Percentual:",
    len(outliers_family) / len(df_analysis) * 100
)
# %%

# coluna para identificar os outliers utilizando os limites globais
q1_global = df["sales"].quantile(0.25)
q3_global = df["sales"].quantile(0.75)

iqr_global = q3_global - q1_global

lower_global = q1_global - 1.5 * iqr_global
upper_global = q3_global + 1.5 * iqr_global

df_analysis["outlier_global"] = (
    (df_analysis["sales"] < lower_global) |
    (df_analysis["sales"] > upper_global)
)
# %%

# Comparaçao do IQR

comparison = pd.DataFrame({
    "method": ["Global IQR", "Family IQR"],
    "outliers": [
        df_analysis["outlier_global"].sum(),
        df_analysis["outlier_family"].sum()
    ]
})

comparison["percentage"] = (
    comparison["outliers"] / len(df_analysis) * 100
)

comparison

# %%

'''
Global	Família	Interpretação
False	False	Normal nas duas abordagens
True	False	Incomum globalmente, mas normal na família
False	True	Normal globalmente, mas incomum na família
True	True	Incomum nas duas abordagens
'''
pd.crosstab(
    df_analysis["outlier_global"],
    df_analysis["outlier_family"],
    margins=True
)
# %%

family_analysis = df_analysis.groupby("family").agg(
    total_records=("sales", "size"),
    total_sales=("sales", "sum"),
    avg_sales=("sales", "mean"),
    global_outliers=("outlier_global", "sum"),
    family_outliers=("outlier_family", "sum")
)

family_analysis["global_outlier_pct"] = (
    family_analysis["global_outliers"] /
    family_analysis["total_records"] * 100
)

family_analysis["family_outlier_pct"] = (
    family_analysis["family_outliers"] /
    family_analysis["total_records"] * 100
)

family_analysis.sort_values(
    "family_outlier_pct",
    ascending=False
)
# %%


family_analysis[
    ["global_outlier_pct", "family_outlier_pct"]
].plot(
    kind="bar",
    figsize=(18, 6)
)

plt.title("Global vs Family IQR")
plt.ylabel("Outliers (%)")
plt.xlabel("Product Family")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()
# %%

# Validação final e exportação
df_clean = df_clean.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

required = [
    "date",
    "store_nbr",
    "family",
    "sales",
    "onpromotion"
]

assert df_clean[required].notna().all().all()

assert not df_clean.duplicated(
    subset=key
).any()

assert (df_clean["sales"] >= 0).all()

assert (df_clean["onpromotion"] >= 0).all()
# %%

from pathlib import Path

output = Path("../data/processed")
output.mkdir(parents=True, exist_ok=True)

df_clean.to_csv(
    output / "train_clean.csv",
    index=False
)
# %%

def quality_summary(data):

    dates = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    return {
        "Total records": len(data),

        "Missing values": data.isna().sum().sum(),

        "Exact duplicate records":
            data.duplicated().sum(),

        "Duplicate business keys":
            data.duplicated(
                subset=["date", "store_nbr", "family"]
            ).sum(),

        "Negative sales":
            (data["sales"] < 0).sum(),

        "Negative promotions":
            (data["onpromotion"] < 0).sum(),

        "Invalid dates":
            dates.isna().sum(),

        "Invalid store identifiers":
            (~data["store_nbr"].isin(range(1, 55))).sum(),

        "Empty product families":
            (
                data["family"].isna() |
                data["family"].str.strip().eq("")
            ).sum(),

        "Zero sales records":
            (data["sales"] == 0).sum(),

        "Total sales volume":
            data["sales"].sum()
    }
# %%
quality_comparison = pd.DataFrame({
    "Before cleaning": quality_summary(df),
    "After cleaning": quality_summary(df_clean)
})

quality_comparison["Difference"] = (
    quality_comparison["After cleaning"] -
    quality_comparison["Before cleaning"]
)

quality_comparison
# %%
print(
    quality_comparison.to_markdown(
        floatfmt=".2f"
    )
)
# %%

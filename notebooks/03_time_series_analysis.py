# %%

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import display

# %%
df = pd.read_csv(
    "../data/processed/train_clean.csv",
    parse_dates=["date"]
)

df = df.sort_values("date")
# %%

cutoff = df["date"].max() - pd.Timedelta(days=14)

df_dev = df[
    df["date"] < cutoff
].copy()

df_holdout = df[
    df["date"] >= cutoff
].copy()
# %%

# data inicial, data final, quantidade de dias únicos, 
# datas ausentes no calendário e número de registros por dia
expected_dates = pd.date_range(
    df_dev["date"].min(),
    df_dev["date"].max(),
    freq="D"
)

observed_dates = pd.DatetimeIndex(
    df_dev["date"].unique()
)

missing_dates = expected_dates.difference(
    observed_dates
)

print("Missing dates:", missing_dates)

daily_records = df_dev.groupby("date").size()

daily_records.describe()

# %%

# série temporal agregada por data
daily_sales = (
    df_dev.groupby("date")["sales"]
    .sum(min_count=1)
    .sort_index()
    .asfreq("D")
)
# %%

# Gráfico de vendas diárias
daily_sales.plot(
    figsize=(16, 5),
    title="Daily Recorded Sales"
)

plt.ylabel("Aggregated sales")
plt.xlabel("Date")
plt.grid(alpha=0.2)
plt.show()
# %%

# Adicionando médias móveis de 7 e 28 dias
trend_analysis = pd.DataFrame({
    "sales": daily_sales,
    "ma_7": daily_sales.rolling(
        7, min_periods=7
    ).mean(),
    "ma_28": daily_sales.rolling(
        28, min_periods=28
    ).mean()
})

trend_analysis.plot(
    figsize=(16, 6),
    alpha=0.8
)

plt.title("Sales Trend Analysis")
plt.ylabel("Aggregated sales")
plt.show()
# %%

# Sazonalidade semanal e mensal
daily_df = daily_sales.rename(
    "sales"
).reset_index()

daily_df["day_of_week"] = (
    daily_df["date"].dt.day_of_week
)

daily_df["month"] = daily_df["date"].dt.month

daily_df["year"] = daily_df["date"].dt.year
# %%

# Análise semanal
weekday_analysis = (
    daily_df.groupby("day_of_week")
    .agg(
        avg_sales=("sales", "mean"),
        median_sales=("sales", "median"),
        std_sales=("sales", "std"),
        observed_days=("sales", "count")
    )
)

weekday_analysis.index = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday",
    "Sunday"
]

weekday_analysis["avg_sales"].plot(
    kind="bar",
    figsize=(10, 4)
)

plt.title("Average Sales by Weekday")
plt.xticks(rotation=45)
plt.show()

display(weekday_analysis)
# %%

# Análise mensal
monthly_analysis = daily_df.groupby(
    ["year", "month"]
).agg(
    total_sales=("sales", "sum"),
    avg_daily_sales=("sales", "mean"),
    observed_days=("sales", "count")
)

monthly_analysis
# %%

# Gráfico de padrão de vendas mensal
monthly_comparison = (
    monthly_analysis["avg_daily_sales"]
    .unstack("year")
)

monthly_comparison.plot(
    figsize=(12, 5),
    marker="o"
)

plt.title("Monthly Sales Patterns by Year")
plt.show()
# %%

# Análise temporal por loja e família
segment = df_dev[
    (df_dev["store_nbr"] == 1) &
    (df_dev["family"] == "GROCERY I")
].copy()

segment_sales = (
    segment.set_index("date")["sales"]
    .sort_index()
    .asfreq("D")
)

# %%

selected = df_dev[
    (df_dev["store_nbr"] == 1) &
    df_dev["family"].isin([
        "GROCERY I", "BEAUTY"
    ])
]

family_series = selected.pivot(
    index="date",
    columns="family",
    values="sales"
).sort_index().asfreq("D")

family_series.plot(
    subplots=True,
    figsize=(14, 8)
)

plt.tight_layout()
plt.show()
# %%

# Tendencia 
family_trend = family_series.rolling(
    window=28,
    min_periods=28
).mean()

family_trend.plot(
    subplots=True,
    figsize=(14, 8),
    title="Sales Trends by Product Family",
    grid=True
)

plt.tight_layout()
plt.show()
# %%

# Sazonalidade nas familiasa
family_weekday = family_series.groupby(
    family_series.index.day_of_week
).mean()

family_weekday.index = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

display(family_weekday)
# %%

# Nomalizando esultados pela média semanal
weekday_normalized = (
    family_weekday / family_weekday.mean()
) * 100

weekday_normalized.plot(
    kind="bar",
    figsize=(12, 5)
)

plt.axhline(100, color="black", linestyle="--")
plt.title("Relative Weekly Sales Patterns")
plt.ylabel("Sales Index")
plt.xticks(rotation=45)
plt.show()

# %%

# Frequência de vendas zeradas
zero_sales = pd.DataFrame({
    "observed_days": family_series.count(),
    "zero_sales_days": family_series.eq(0).sum(),
    "missing_days": family_series.isna().sum()
})

zero_sales["zero_sales_pct"] = (
    zero_sales["zero_sales_days"] /
    zero_sales["observed_days"]
) * 100

display(zero_sales.round(2))
# %%

# Autocorrelação

print("Lag 1:", daily_sales.autocorr(lag=1))

print("Lag 7:", daily_sales.autocorr(lag=7))

print("Lag 14:", daily_sales.autocorr(lag=14))

print("Lag 28:", daily_sales.autocorr(lag=28))

# %%

# Autocorrelação entre os primeiros 28 lags
autocorrelation = pd.Series({
    lag: daily_sales.autocorr(lag=lag)
    for lag in range(1, 29)
})

autocorrelation.plot(
    kind="bar",
    figsize=(14, 5)
)

plt.axhline(0, color="black")
plt.title("Sales Autocorrelation")
plt.xlabel("Lag (days)")
plt.ylabel("Correlation")
plt.show()
# %%

# Calcular a autocorrelação do segmento
segment_autocorrelation = pd.Series({
    lag: segment_sales.autocorr(lag=lag)
    for lag in range(1, 29)
})

display(segment_autocorrelation)

autocorr_comparison = pd.DataFrame({
    "total_sales": autocorrelation,
    "segment_sales": segment_autocorrelation
})

autocorr_comparison.index.name = "lag"

autocorr_comparison["difference"] = (
    autocorr_comparison["total_sales"] -
    autocorr_comparison["segment_sales"]
)

display(autocorr_comparison.round(4))

display(
    autocorr_comparison.loc[[1, 7, 14, 21, 28]]
    .round(4)
)

autocorr_comparison[
    ["total_sales", "segment_sales"]
].plot(
    kind="bar",
    figsize=(16, 6),
    width=0.8
)

plt.axhline(0, color="black")
plt.title("Autocorrelation: Total Sales vs Segment Sales")
plt.xlabel("Lag (days)")
plt.ylabel("Autocorrelation")
plt.ylim(-1, 1)
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.2)
plt.show()
# %%

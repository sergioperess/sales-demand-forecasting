# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# %%

df = pd.read_csv("../data/raw/train.csv", 
                 parse_dates=["date"])
df.head(5)

# %%

# Quantas linhas e colunas existem no dataset?
df.shape
print("Linhas:", df.shape[0])
print("Colunas:", df.shape[1])

# %%

# Quais são os tipos de dados de cada coluna?
df.dtypes
df.info()

# %%

# Qual é o período histórico disponível?
print("Início:", df['date'].min())
print("Fim:", df['date'].max())

# %%

# [ ] Quantas lojas diferentes existem?

df["store_nbr"].nunique()

# %%

# Quantas famílias de produtos existem?
df["family"].nunique()

# %%

# Descobrir as cinco famílias de produtos com maior volume total de vendas.

df.groupby("family")["sales"].sum().sort_values(
    ascending=False
).head(5)

# %%

# Existem valores nulos?

df.isna().sum()

# %%

# Existem registros duplicados?
df.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()

# %%

# Linhas duplicadas
df[df.duplicated(
    subset=["date", "store_nbr", "family"],
    keep=False
)]
# %%

# Qual é o volume médio de vendas por registro?
df["sales"].mean()
# %%

# Medidas descritivas
df["sales"].describe().map("{:,.2f}".format)
# %%

# Existem registros com vendas iguais a zero?
df[df["sales"] == 0]

# %%

# Soma das linhas de vendas igual a 0
(df["sales"] == 0).sum()

# %%

# Qual é a variável que desejamos prever?
y = df["sales"]
# %%

# últimos 15 dias do histórico rotulado para um futuro teste interno
cutoff = df["date"].max() - pd.Timedelta(days=14)

df_dev = df[df["date"] < cutoff].copy()
df_holdout = df[df["date"] >= cutoff].copy()
# %%

# Valores nulos por coluna
df_dev.isna().sum()

# %%

# Valores duplicados 
df_dev.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()
# %%

# Verificar valores negativos de sales
(df_dev["sales"] < 0).sum()
# %%

# Verificar valores negativos de onpromotion 
(df_dev["onpromotion"] < 0).sum()


# %%

# Calcular a proporção de registros com vendas iguais a zero
(df_dev["sales"] == 0).mean()*100

# %%

zero_percentage = (df_dev["sales"] == 0).mean() * 100

print(f"Zero sales: {zero_percentage:.2f}%")


# %%

# Registrar inconsistências encontradas, sem corrigi-las ainda

quality_report = pd.DataFrame({
    "Metric": [
        "Total records",
        "Missing values",
        "Duplicate keys",
        "Negative sales",
        "Negative promotions",
        "Zero sales"
    ],
    "Count": [
        len(df_dev),
        df_dev.isna().sum().sum(),
        df_dev.duplicated(
            subset=["date", "store_nbr", "family"]
        ).sum(),
        (df_dev["sales"] < 0).sum(),
        (df_dev["onpromotion"] < 0).sum(),
        (df_dev["sales"] == 0).sum()
    ]
})

quality_report["Percentage"] = (
    quality_report["Count"] / len(df_dev) * 100
)

quality_report
# %%

# Estatísticas descritivas
df_dev["sales"].describe().map("{:,.2f}".format)

# %%

# Medidas Estatíticas
sales = df_dev["sales"]

mean = sales.mean()
median = sales.median()
std = sales.std()

q1 = sales.quantile(0.25)
q3 = sales.quantile(0.75)

iqr = q3 - q1

upper_bound = q3 + 1.5 * iqr

outliers = sales[sales > upper_bound]

outlier_count = len(outliers)

outlier_percentage = (
    outlier_count / sales.count()
) * 100


print(f"Mean: {mean:.2f}")
print(f"Median: {median:.2f}")
print(f"Q1: {q1:.2f}")
print(f"Q3: {q3:.2f}")
print(f"IQR: {iqr:.2f}")
print(f"Upper bound: {upper_bound:.2f}")
print(f"Outliers: {outlier_count}")
print(f"Percentage: {outlier_percentage:.2f}%")

# %%

skewness = sales.skew()

print(f"Skewness: {skewness:.4f}")

# Minha hipótese é que o dataset apresentará uma forte assimetria positiva,
# considerando a diferença entre média e mediana observada anteriormente

# %%

# Datafame de outlier
outlier_df = df_dev[
    df_dev["sales"] > upper_bound
]

outlier_df.sort_values(
    "sales",
    ascending=False
).head(10)
# %%

# Porcentagem de outlier por familia
df_dev["is_outlier"] = (
    df_dev["sales"] > upper_bound
)

outliers_by_family = (
    df_dev
    .groupby("family")["is_outlier"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

outliers_by_family.head(10)

# %%

# Histogram de vendas
plt.figure(figsize=(12, 6))

plt.hist(
    sales,
    bins=50,
    color="steelblue",
    edgecolor="black"
)

plt.title("Sales Distribution")
plt.xlabel("Sales")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)

plt.show()

# %%

# Histograma com transformação logarítmica
# Quando temos valores muito dispersos, um histograma convencional pode dificultar a identificação de padrões.
sales_log = np.log1p(sales)

plt.figure(figsize=(12, 6))

plt.hist(
    sales_log,
    bins=50,
    color="seagreen",
    edgecolor="black"
)

plt.title("Log-Transformed Sales Distribution")
plt.xlabel("Log(1 + Sales)")
plt.ylabel("Frequency")
plt.grid(axis="y", alpha=0.3)

plt.show()
# %%

# Compando os Histogramas
fig, axes = plt.subplots(
    1, 2,
    figsize=(16, 6)
)

axes[0].hist(
    sales,
    bins=50,
    color="steelblue",
    edgecolor="black"
)

axes[0].set_title("Original Sales Distribution")
axes[0].set_xlabel("Sales")
axes[0].set_ylabel("Frequency")

axes[1].hist(
    sales_log,
    bins=50,
    color="seagreen",
    edgecolor="black"
)

axes[1].set_title("Log-Transformed Distribution")
axes[1].set_xlabel("Log(1 + Sales)")
axes[1].set_ylabel("Frequency")

plt.tight_layout()
plt.show()
# %%
top_families = (
    df_dev
    .groupby("family")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .index
)

top_families
# %%

df_top = df_dev[
    df_dev["family"].isin(top_families)
].copy()

df_top.boxplot(
    column="sales",
    by="family",
    figsize=(14, 7),
    rot=30
)

plt.title("Sales Distribution by Product Family")
plt.suptitle("")
plt.xlabel("Product Family")
plt.ylabel("Sales")
plt.tight_layout()

plt.show()
# %%

df_top.boxplot(
    column="sales",
    by="family",
    figsize=(14, 7),
    showfliers=False,
    rot=30
)

plt.title("Sales Distribution by Product Family")
plt.suptitle("")
plt.ylabel("Sales")
plt.show()
# %%

# Identificar as 10 famílias com maior soma de vendas
top_families = (
    df_dev
    .groupby("family")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

top_families.map("{:,.2f}".format)

# %%

# Identificar as 10 lojas com maior soma de vendas
top_stores = (
    df_dev
    .groupby("store_nbr")["sales"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

top_stores.map("{:,.2f}".format)
# %%

# Calcular a média de vendas por família
avg_sales_family = (
    df_dev
    .groupby("family")["sales"]
    .mean()
    .sort_values(ascending=False)
)

avg_sales_family
# %%

family_analysis = (
    df_dev
    .groupby("family")
    .agg(
        total_sales=("sales", "sum"),
        avg_sales=("sales", "mean"),
        median_sales=("sales", "median"),
        std_sales=("sales", "std"),
        max_sales=("sales", "max"),
        records=("sales", "count")
    )
    .sort_values("total_sales", ascending=False)
)

family_analysis
# %%

# Calcular a proporção de vendas iguais a zero por família
df_dev["zero_sales"] = df_dev["sales"].eq(0)

zero_by_family = (
    df_dev
    .groupby("family")["zero_sales"]
    .mean()
    .mul(100)
    .sort_values(ascending=False)
)

zero_by_family
# %%

# Comparar vendas médias com e sem promoção
df_dev["has_promotion"] = (
    df_dev["onpromotion"] > 0
)

df_beverages = df_dev[
    df_dev["family"] == "BEVERAGES"
]

promotion_analysis = (
    df_beverages
    .groupby("has_promotion")
    .agg(
        avg_sales=("sales", "mean"),
        median_sales=("sales", "median"),
        total_sales=("sales", "sum"),
        records=("sales", "count")
    )
)

promotion_analysis
# %%

# Calcular a diferença percentual observada
avg_promo = promotion_analysis.loc[
    True, "avg_sales"
]

avg_normal = promotion_analysis.loc[
    False, "avg_sales"
]

if avg_normal != 0:
    sales_difference = (
        avg_promo / avg_normal - 1
    ) * 100

    print(f"Sales difference: {sales_difference:.2f}%")
# %%

# Construir um gráfico da evolução diária das vendas
daily_sales = (
    df_beverages
    .groupby("date")["sales"]
    .sum()
    .sort_index()
)

daily_sales

plt.figure(figsize=(16, 6))

plt.plot(
    daily_sales.index,
    daily_sales.values,
    color="steelblue",
    linewidth=0.8
)

plt.title("Daily Sales Evolution - Beverages")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(alpha=0.3)
plt.show()

# %%

# Adicionando uma média móvel
rolling_mean = daily_sales.rolling(
    window=30
).mean()

plt.figure(figsize=(16, 6))

plt.plot(
    daily_sales,
    label="Daily Sales",
    alpha=0.4
)

plt.plot(
    rolling_mean,
    label="30-Observation Moving Average",
    color="red",
    linewidth=2
)

plt.title("Daily Sales and Moving Average")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.show()
# %%

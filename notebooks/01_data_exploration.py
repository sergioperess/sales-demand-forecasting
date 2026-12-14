# %%
import pandas as pd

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
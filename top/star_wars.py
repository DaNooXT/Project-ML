# %%

import pandas as pd

df = pd.read_parquet("data/dados_clones.parquet")

df.head(10)

# %%

features = [
    "Massa(em kilos)",
    "Estatura(cm)",
    "Distância Ombro a ombro",
    "Tamanho do crânio",
    "Tamanho dos pés",
    "Tempo de existência(em meses)" 
]

target = "General Jedi encarregado"

x = df[features]
y = df[target]

x = x.replace({
    "Tipo 1": 1,
    "Tipo 2": 2,
    "Tipo 3": 3,
    "Tipo 4": 4,
    "Tipo 5": 5,
})

print(x)

# %%

from sklearn import tree

model = tree.DecisionTreeClassifier(random_state=42)

model.fit(x, y)

# %% 

import matplotlib.pyplot as plt

plt.figure(dpi=500)

tree.plot_tree(
    model,
    feature_names=features,
    class_names=y.unique(),
    filled=True,
    max_depth=3
)
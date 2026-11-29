# %% 
import pandas as pd

df = pd.read_excel("data/dados_frutas.xlsx")
df.head(10)

# %%

from sklearn import tree

arvore = tree.DecisionTreeClassifier(random_state=42)

# %%

y = df['Fruta']

caracteristicas = ["Arredondada", "Suculenta", "Vermelha", "Doce"]
x = df[caracteristicas]


# %%
# ISSO E ML PORAAAAA!!!

#passa a covariavreis e a variaveis resposta
arvore.fit(x, y)

# %%

arvore.predict([[0,0,1,1]])

# %%

import matplotlib.pyplot as plt

plt.figure(dpi=500)

tree.plot_tree(
    arvore,
    feature_names=caracteristicas,
    class_names=y.unique(),
    filled=True
)
# %%

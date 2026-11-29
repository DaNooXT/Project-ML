# %%

import pandas as pd

df = pd.read_excel("data/dados_cerveja.xlsx")
df.head(10)

# %%

features = ["temperatura", "copo", "espuma", "cor"]
target = "classe"

x = df[features]
y = df[target]

x = x.replace({
    "mud": 1, "pint": 2,
    "sim": 1, "não": 0,
    "escura": 0, "clara": 1
})

# %%

from sklearn import tree


model = tree.DecisionTreeClassifier(random_state=42)

model.fit(x, y)

# %% 
import matplotlib.pyplot as plt

plt.figure(dpi=500)

tree.plot_tree(
    model,
    class_names=y.unique(),
    feature_names=features,
    filled=True
)
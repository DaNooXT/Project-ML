# %%

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

data_file = Path(__file__).resolve().parent.parent / "data" / "dados_cerveja_nota.xlsx"
df = pd.read_excel(data_file)

df["aprovado"] = (df["nota"] >= 5).astype(int)

df

# %%

from sklearn import linear_model

reg = (linear_model.
       LogisticRegression(
           penalty=None,
           fit_intercept=True
       ))

reg.fit(df[["cerveja"]], df["aprovado"])

reg_predict = reg.predict(df[["cerveja"]].drop_duplicates())
reg_proba = reg.predict_proba(df[["cerveja"]].drop_duplicates())

plt.plot(
    df["cerveja"],
    df["aprovado"],
    "o",
    color="royalblue"
)

plt.grid(True)
plt.title("Cerveja vs Aprovaçao")
plt.xlabel("cervejas")
plt.ylabel("Aprovaçao")

plt.plot(
    df["cerveja"].drop_duplicates(),
    reg_predict,
    color="tomato"
)

plt.plot(
    df["cerveja"].drop_duplicates(),
    reg_proba,
    color="purple"
)

# %%

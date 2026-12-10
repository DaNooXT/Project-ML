# %% 

import pandas as pd 
from pathlib import Path

file = Path(__file__).resolve().parent.parent / "data" / "Dados Comunidade (respostas) - dados.csv"

df = pd.read_csv(file)
df


# %% 

df = df.replace({"Sim":1, "Não":0})

dammy_vars = [
    "Como conheceu o Téo Me Why?",
    "Quantos cursos acompanhou do Téo Me Why?",
    "Estado que mora atualmente",	
    "Área de Formação",	
    "Tempo que atua na área de dados",
    "Posição da cadeira (senioridade)",
]

num_vars = [
    "Curte games?",
    "Curte futebol?",
    "Curte livros?",	
    "Curte jogos de tabuleiro?",	
    "Curte jogos de fórmula 1?",
    'Curte jogos de MMA?',
    'Idade',
]


df_analize = pd.get_dummies(df[dammy_vars]).astype(int)
df_analize[num_vars] = df[num_vars].copy()
df_analize["Pessoa Feliz"] = (
    df["Você se considera uma pessoa feliz?"].astype(int).copy()
)
df_analize

# %% 

from sklearn import tree
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB


features = df_analize.columns[:-1].tolist()
target = df_analize.columns[-1]

X = df_analize[features]
y = df_analize[target]

arvore = (
    tree
    .DecisionTreeClassifier(
        random_state=42,
        min_samples_leaf=5
    ).fit(X, y)
)

regressao_linear = LinearRegression().fit(X, y)
naive_bayes = GaussianNB().fit(X, y)

# %%

arvore_predict = arvore.predict(X)
regressao_linear_predict = regressao_linear.predict(X)
naive_bayes_predict = naive_bayes.predict_proba(X)[:, 1]

df_predict = df_analize[["Pessoa Feliz"]]
df_predict["arvore_predict"] = arvore_predict
df_predict["arvore_proba"] = arvore.predict_proba(X)[:,1]
df_predict["regressao_linear_predict"] = regressao_linear_predict
df_predict["naive_bayes_predict"] = naive_bayes_predict

# %%

from sklearn import metrics

acc_arvore = metrics.accuracy_score(df_predict["Pessoa Feliz"], df_predict["arvore_predict"])
precision_arvore = metrics.precision_score(df_predict["Pessoa Feliz"], df_predict["arvore_predict"])
recall_arvore = metrics.recall_score(df_predict["Pessoa Feliz"], df_predict["arvore_predict"])
roc_arvore = metrics.roc_curve(df_predict["Pessoa Feliz"], df_predict["arvore_proba"])
roc_regressao_linear = metrics.roc_curve(
    df_predict["Pessoa Feliz"],
    df_predict["regressao_linear_predict"]
)
roc_naive_bayes = metrics.roc_curve(
    df_predict["Pessoa Feliz"],
    df_predict["naive_bayes_predict"]
)

# %%

import matplotlib.pyplot as plt

plt.figure(dpi=400)

plt.plot(roc_arvore[0], roc_arvore[1], 'o-', label="Árvore de decisão")
plt.plot(
    roc_regressao_linear[0],
    roc_regressao_linear[1],
    'o-',
    label="Linear Regression"
)
plt.plot(
    roc_naive_bayes[0],
    roc_naive_bayes[1],
    'o-',
    label="Gaussian Naive Bayes"
)
plt.grid(True)
plt.title("ROC Curve")
plt.xlabel("1 - Especificidade")
plt.ylabel("Recall")
plt.legend()

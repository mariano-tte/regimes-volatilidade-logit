"""Previsão de regimes de alta volatilidade do S&P 500 com regressão logística.

Rótulo (definido antes da modelagem): dia t está em regime de alta volatilidade se a
volatilidade realizada dos 21 dias seguintes ficar acima do percentil 75 do conjunto de
treino. Variáveis: retorno, retorno absoluto e volatilidade passada (5 e 21 dias).
Divisão temporal: 70% treino, 30% teste (sem embaralhar).
Dados: S&P 500 do pacote arch, sem download.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from arch.data import sp500
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

preco = sp500.load()["Adj Close"]
r = np.log(preco).diff().dropna()

base = pd.DataFrame({
    "ret": r,
    "ret_abs": r.abs(),
    "vol5": r.rolling(5).std(),
    "vol21": r.rolling(21).std(),
})
# Volatilidade realizada futura (dias t+1 até t+21)
futura = r.rolling(21).std().shift(-21)
base = base.dropna()
futura = futura.loc[base.index].dropna()
base = base.loc[futura.index]

corte = int(len(base) * 0.7)
limiar = futura.iloc[:corte].quantile(0.75)
y = (futura > limiar).astype(int)

X = base.values
modelo = LogisticRegression(max_iter=1000).fit(X[:corte], y.iloc[:corte])
prob = modelo.predict_proba(X[corte:])[:, 1]
pred = (prob > 0.5).astype(int)

resultado = pd.DataFrame({
    "metrica": ["AUC", "acurácia", "taxa_base_alta_vol"],
    "valor": [roc_auc_score(y.iloc[corte:], prob),
              accuracy_score(y.iloc[corte:], pred),
              y.iloc[corte:].mean()],
})
print(resultado.to_string(index=False, float_format="%.3f"))

Path("saidas").mkdir(exist_ok=True)
resultado.to_csv("saidas/metricas_logit.csv", index=False)

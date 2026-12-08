# Regimes de alta volatilidade com regressão logística

Previsão de regimes de alta volatilidade do S&P 500 a partir de retornos e volatilidades passadas, com regressão logística.

## Pergunta

Informações passadas de retorno e volatilidade ajudam a prever se a volatilidade das próximas três semanas será alta?

## Dados

Série do S&P 500 incluída no pacote `arch`. Não requer download.

## Metodologia

- **Rótulo** (definido antes da modelagem): regime de alta volatilidade = volatilidade realizada dos 21 dias seguintes acima do percentil 75 do treino.
- **Variáveis:** retorno do dia, retorno absoluto, volatilidade dos últimos 5 e 21 dias.
- **Divisão temporal:** 70% para treino e 30% para teste, sem embaralhar.
- **Métricas:** AUC e acurácia.

## Resultados

- AUC de 0,65: poder preditivo modesto.
- Acurácia de 94%, mas a taxa base de alta volatilidade no teste é de apenas 5,8%. Um modelo que nunca prevê alta volatilidade já teria 94% de acurácia; por isso a AUC é a métrica principal.

## Limitações

- O limiar do rótulo depende da amostra de treino.
- Modelo simples, sem testes de robustez nem de outros horizontes.

## Estrutura

- `analise.py`: script completo.
- `saidas/metricas_logit.csv`: AUC, acurácia e taxa base.

## Como reproduzir

```bash
pip install -r requirements.txt
python analise.py
```

# Fraud detection challenge

**Italiano** · [English](README.en.md)

Un modello che individua le transazioni fraudolente con carta di credito, sviluppato per una challenge a squadre organizzata dal **Career Service del Politecnico di Milano** con **Polimi Data Scientists (PMDS)**, l'associazione di cui faccio parte. Il nostro team di 6 persone ha presentato questa soluzione e si è classificato **2° su 10 squadre**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/frodi_vs_disturbati_it_dark.png">
  <img alt="Frodi intercettate al variare dei clienti legittimi segnalati: a parità di clienti segnalati il modello intercetta il 99,0% delle frodi, la regola statica il 64,3%." src="docs/img/frodi_vs_disturbati_it_light.png">
</picture>

## Risultati

- **PR-AUC 0,972** sul test set (marzo-giugno 2020), mai visto dal modello.
- A parità di clienti legittimi segnalati, il modello intercetta il **98,9% delle frodi**, contro il 64,3% di una regola statica (notte e importo > 200 $).
- **Regge nel tempo:** sui sei mesi successivi, senza riaddestramento, la PR-AUC resta a 0,952.

## Approccio

- **Split temporale:** il modello impara dal 2019 e viene giudicato sul 2020, perché le frodi arrivano a raffiche e uno split casuale gonfierebbe i risultati.
- **Feature dinamiche:** oltre alla singola transazione, il modello vede il comportamento recente della carta (spesa nell'ultima ora e nelle ultime 24 ore, importo rispetto alle abitudini del cliente).
- **Random Forest** con pesi bilanciati, perché le frodi sono solo lo 0,6% delle transazioni.
- **Soglie di allerta scelte sulla validazione**, in base a quanti clienti legittimi si accetta di disturbare.

Tutti i dettagli (tabelle, test mese per mese, feature più importanti) sono nel [report PDF](reports/random_forest_risultati.pdf).

## Come eseguirlo

Serve [uv](https://docs.astral.sh/uv/). Scarica il dataset [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) da Kaggle (sintetico, licenza CC0) e metti `fraudTrain.csv` e `fraudTest.csv` in `data/`. Poi:

```bash
uv sync
uv run python -m fraude_detection.train     # training e test
uv run python -m fraude_detection.holdout   # test sui sei mesi successivi
```

# Fraud detection challenge

**Italiano** · [English](README.en.md)

Un modello che individua le transazioni fraudolente con carta di credito, sviluppato per una challenge a squadre del Politecnico di Milano.

## Il contesto

La challenge è stata organizzata dal **Career Service del Politecnico di Milano** in collaborazione con **Polimi Data Scientists (PMDS)**, l'associazione studentesca di data science del Politecnico, di cui faccio parte.

Si lavorava a squadre: il nostro team di **6 persone** ha sviluppato la soluzione contenuta in questo repository e poi l'ha presentata alla chiusura della challenge.

## Il problema

Dato lo storico delle transazioni con carta di credito, bisogna segnalare quelle fraudolente. Ci sono due difficoltà:

- **Le frodi sono rarissime:** circa lo 0,6% delle transazioni. Un modello che dice sempre "legittima" ha il 99,4% di accuratezza e non serve a niente.
- **Ogni segnalazione ha un costo:** bloccare o verificare una transazione legittima disturba un cliente. L'obiettivo è prendere più frodi possibile disturbando il minor numero possibile di clienti.

Il punto di confronto è una regola statica del tipo "segnala le transazioni notturne sopra i 200 $".

## Il nostro approccio

**1. Split temporale, non casuale.** Le frodi arrivano a raffiche sulla stessa carta: con uno split casuale, parti della stessa raffica finirebbero sia nel train sia nel test e i risultati sarebbero gonfiati. Il modello impara quindi dal passato e viene giudicato sul futuro:

| Set | Periodo | Transazioni | Frodi | Uso |
|---|---|---|---|---|
| Train | 2019 | 924.850 | 5.220 (0,56%) | Addestramento |
| Validazione | gen-feb 2020 | 99.993 | 679 (0,68%) | Scelta delle soglie di allerta |
| Test | mar-giu 2020 | 271.832 | 1.607 (0,59%) | Giudizio finale |

**2. Feature dinamiche.** Oltre ai dati della singola transazione (importo, ora, categoria, età del cliente, distanza dal negozio), il modello vede **come la transazione si confronta con il comportamento recente della carta**: quante transazioni e quanta spesa nell'ultima ora, nelle ultime 24 ore e negli ultimi 7 giorni, l'importo rispetto alle abitudini del cliente, l'attività notturna recente, l'uso di una categoria mai vista. Ogni feature usa solo informazioni disponibili al momento della transazione, mai le etichette di frode.

**3. Random Forest** con 300 alberi e pesi bilanciati tra le classi (`class_weight="balanced_subsample"`) per compensare la rarità delle frodi.

**4. Soglie decise sulla validazione.** Invece della soglia fissa a 0,5, la soglia viene scelta sulla validazione per ottenere una certa quota di clienti legittimi segnalati, e poi applicata invariata al test.

## Risultati sul test

Sul test set, mai visto dal modello: **PR-AUC 0,972** (ROC-AUC 0,998).

| Configurazione | Frodi intercettate | Precision | Importo frodato coperto | Legittimi segnalati | Falsi allarmi per frode |
|---|---|---|---|---|---|
| Regola statica: notte e importo > 200 $ | 64,3% | 27,2% | 83,1% | 1,02% | 2,68 |
| **Random Forest, 0,10% legittimi segnalati** | **94,3%** | **87,6%** | **97,6%** | **0,08%** | **0,14** |
| Random Forest, 0,25% legittimi segnalati | 97,8% | 70,8% | 99,6% | 0,24% | 0,41 |
| Random Forest, stessi legittimi segnalati della regola | 98,9% | 38,6% | 99,9% | 0,93% | 1,59 |

A parità di clienti disturbati, il modello intercetta il **98,9% delle frodi contro il 64,3%** della regola statica. Con la soglia più severa ne intercetta comunque il 94%, con circa un falso allarme ogni 7 frodi.

## Cosa guarda il modello

Le feature più importanti descrivono la **spesa recente della carta**: l'acquisto più grande nelle ultime 24 ore (`max_amt_24h`), la spesa nell'ultima ora (`sum_amt_1h`) e nelle ultime 24 ore (`sum_amt_24h`), poi l'importo della transazione.

Confrontando i valori mediani se ne capisce il motivo:

| | Legittime | Frodi |
|---|---|---|
| Importo della transazione | 47 $ | 397 $ |
| Spesa nell'ultima ora | 54 $ | 805 $ |
| Spesa nelle ultime 24 ore | 234 $ | 2.242 $ |
| Numero di transazioni nelle ultime 24 ore | 4 | 5 |

Quando una carta viene compromessa seguono pochi acquisti, ma molto più grandi del solito, nel giro di poche ore. Il numero di transazioni cambia appena; la spesa esplode.

Il report completo, con la spiegazione delle metriche e dell'importanza delle feature, è in [`reports/random_forest_risultati.pdf`](reports/random_forest_risultati.pdf).

## Struttura

```
src/fraude_detection/
  features.py   costruzione delle feature statiche e dinamiche
  model.py      split temporale, Random Forest, soglie e metriche
  train.py      pipeline completa: feature, training, valutazione
analisi.ipynb   prima esplorazione del dataset
modello.ipynb   training, confronto feature statiche e dinamiche, storia di una carta compromessa
reports/        report dei risultati (PDF)
```

## Come eseguirlo

Serve [uv](https://docs.astral.sh/uv/) e Python 3.14.

1. Scarica `fraudTrain.csv` dal dataset Kaggle [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) e mettilo in `data/fraudTrain.csv`. Il dataset è sintetico (transazioni simulate con il generatore Sparkov, non dati di clienti reali) e ha licenza CC0.
2. Lancia la pipeline:

   ```bash
   uv sync
   uv run python -m fraude_detection.train
   ```

La prima esecuzione calcola le feature e le salva in `data/features.pkl`; le successive le riusano. Il training dura circa 40 secondi e il modello viene salvato in `models/random_forest.joblib`.

## Team

Progetto sviluppato da un team di 6 persone per la challenge organizzata dal Career Service del Politecnico di Milano e da Polimi Data Scientists (PMDS).

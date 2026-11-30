# Fraud detection challenge

**Italiano** · [English](README.en.md)

Un modello che individua le transazioni fraudolente con carta di credito, sviluppato per una challenge a squadre del Politecnico di Milano, dove il nostro team si è classificato **2° su 10 squadre**.

## Il contesto

La challenge è stata organizzata dal **Career Service del Politecnico di Milano** in collaborazione con **Polimi Data Scientists (PMDS)**, l'associazione studentesca di data science del Politecnico, di cui faccio parte.

Si lavorava a squadre: il nostro team di **6 persone** ha sviluppato la soluzione contenuta in questo repository e l'ha presentata alla chiusura della challenge, classificandosi **secondo su 10 squadre**.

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

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/frodi_vs_disturbati_it_dark.png">
  <img alt="Frodi intercettate al variare dei clienti legittimi segnalati: Random Forest con feature dinamiche, Random Forest con sole feature statiche e regola statica. A parità di clienti segnalati il modello intercetta il 99,0% delle frodi, la regola il 64,3%." src="docs/img/frodi_vs_disturbati_it_light.png">
</picture>

Più la curva sta in alto a sinistra, meglio è: più frodi intercettate disturbando meno clienti. La curva è calcolata direttamente sul test set, mentre nella tabella qui sotto le soglie sono scelte sulla validazione: per questo i valori possono differire di qualche decimale (99,0% contro 98,9%).

| Configurazione | Frodi intercettate | Precision | Importo frodato coperto | Legittimi segnalati | Falsi allarmi per frode |
|---|---|---|---|---|---|
| Regola statica: notte e importo > 200 $ | 64,3% | 27,2% | 83,1% | 1,02% | 2,68 |
| **Random Forest, 0,10% legittimi segnalati** | **94,3%** | **87,6%** | **97,6%** | **0,08%** | **0,14** |
| Random Forest, 0,25% legittimi segnalati | 97,8% | 70,8% | 99,6% | 0,24% | 0,41 |
| Random Forest, stessi legittimi segnalati della regola | 98,9% | 38,6% | 99,9% | 0,93% | 1,59 |

A parità di clienti disturbati, il modello intercetta il **98,9% delle frodi contro il 64,3%** della regola statica. Con la soglia più severa ne intercetta comunque il 94%, con circa un falso allarme ogni 7 frodi.

## Test esteso: sei mesi dopo

Il dataset Kaggle contiene un secondo file, `fraudTest.csv`, con le transazioni dal 21 giugno al 31 dicembre 2020: 555.719 transazioni, 2.145 frodi (0,39%). Lo abbiamo usato come ulteriore test, **senza riaddestrare il modello né cambiare le soglie**: stesso modello addestrato sul 2019, stesse soglie scelte su gennaio-febbraio 2020.

Risultato: **PR-AUC 0,952** (ROC-AUC 0,996), poco sotto lo 0,972 del test principale.

| Configurazione | Frodi intercettate | Precision | Importo frodato coperto | Legittimi segnalati | Falsi allarmi per frode |
|---|---|---|---|---|---|
| Regola statica: notte e importo > 200 $ | 63,5% | 19,4% | 83,6% | 1,02% | 4,16 |
| **Random Forest, 0,10% legittimi segnalati** | **92,1%** | **84,4%** | **96,7%** | **0,07%** | **0,19** |
| Random Forest, 0,25% legittimi segnalati | 96,3% | 64,2% | 98,7% | 0,21% | 0,56 |
| Random Forest, stessi legittimi segnalati della regola | 98,3% | 28,9% | 99,8% | 0,94% | 2,46 |

Il modello regge bene anche nei sei mesi successivi al test principale, fino a 10 mesi dopo la fine dei dati di validazione. Mese per mese, con la soglia più severa, intercetta tra il 91% e il 95% delle frodi, tranne a **dicembre (87,6%)**. È il mese degli acquisti natalizi: le transazioni raddoppiano e i clienti legittimi fanno più acquisti al giorno (7 nelle 24 ore invece di 4-5, come mediana). I singoli importi restano normali, ma la spesa nelle 24 ore cresce (per l'1% delle transazioni più alte supera i 2.300 $, contro circa 1.600 $ negli altri mesi), e proprio su questa spesa recente si basa di più il modello. La quota di clienti legittimi segnalati resta sempre sotto l'obiettivo dello 0,10%, quindi le soglie non vanno fuori controllo. In produzione converrebbe riaddestrare il modello periodicamente e tenere d'occhio i periodi stagionali.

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

Le feature dinamiche fanno la differenza: lo stesso Random Forest addestrato solo sulle feature statiche (importo, ora, categoria, dati del cliente) scende a PR-AUC 0,915 e, allo 0,25% di legittimi segnalati, intercetta l'89,8% delle frodi invece del 97,8% (vedi [`modello.ipynb`](modello.ipynb)).

Il report completo, con la spiegazione delle metriche e dell'importanza delle feature, è in [`reports/random_forest_risultati.pdf`](reports/random_forest_risultati.pdf).

## Struttura

```
src/fraude_detection/
  features.py   costruzione delle feature statiche e dinamiche
  model.py      split temporale, Random Forest, soglie e metriche
  train.py      pipeline completa: feature, training, valutazione
  holdout.py    test esteso su fraudTest.csv (giu-dic 2020)
  grafico.py    grafico del README (in docs/img/)
analisi.ipynb   prima esplorazione del dataset
modello.ipynb   training, confronto feature statiche e dinamiche, storia di una carta compromessa
reports/        report dei risultati (PDF)
```

## Come eseguirlo

Serve [uv](https://docs.astral.sh/uv/) e Python 3.14.

1. Scarica il dataset Kaggle [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) e metti i due file in `data/fraudTrain.csv` e `data/fraudTest.csv`. Il dataset è sintetico (transazioni simulate con il generatore Sparkov, non dati di clienti reali) e ha licenza CC0.
2. Lancia la pipeline e poi il test esteso:

   ```bash
   uv sync
   uv run python -m fraude_detection.train     # training e test principale
   uv run python -m fraude_detection.holdout   # test esteso su fraudTest.csv
   ```

La prima esecuzione calcola le feature e le salva in `data/`; le successive le riusano. Il training dura circa 40 secondi e il modello viene salvato in `models/random_forest.joblib`, da cui lo legge il test esteso.

## Team

Progetto sviluppato da un team di 6 persone per la challenge organizzata dal Career Service del Politecnico di Milano e da Polimi Data Scientists (PMDS), dove si è classificato secondo su 10 squadre.

# Fraud detection challenge

[Italiano](README.md) · **English**

A model that detects fraudulent credit card transactions, built for a team challenge at Politecnico di Milano, where our team **placed 2nd out of 10 teams**.

## Background

The challenge was organized by the **Politecnico di Milano Career Service** together with **Polimi Data Scientists (PMDS)**, the university's student data science association, of which I am a member.

Participants worked in teams: our team of **6 people** developed the solution in this repository and presented it at the end of the challenge, **placing second out of 10 teams**.

## The problem

Given a history of credit card transactions, flag the fraudulent ones. There are two difficulties:

- **Fraud is very rare:** about 0.6% of transactions. A model that always answers "legitimate" is 99.4% accurate and completely useless.
- **Every alert has a cost:** blocking or checking a legitimate transaction inconveniences a customer. The goal is to catch as much fraud as possible while bothering as few customers as possible.

The baseline is a static rule along the lines of "flag night-time transactions above $200".

## Our approach

**1. Time-based split, not a random one.** Fraud comes in bursts on the same card: with a random split, parts of the same burst would end up in both train and test, inflating the results. So the model learns from the past and is judged on the future:

| Set | Period | Transactions | Frauds | Used for |
|---|---|---|---|---|
| Train | 2019 | 924,850 | 5,220 (0.56%) | Training |
| Validation | Jan-Feb 2020 | 99,993 | 679 (0.68%) | Choosing the alert thresholds |
| Test | Mar-Jun 2020 | 271,832 | 1,607 (0.59%) | Final evaluation |

**2. Dynamic features.** Besides the data of the single transaction (amount, hour, category, customer age, distance from the merchant), the model sees **how the transaction compares with the card's recent behaviour**: number of transactions and amount spent in the last hour, 24 hours and 7 days, the amount compared with the customer's habits, recent night-time activity, and the use of a never-seen category. Every feature uses only information available at the time of the transaction, never the fraud labels.

**3. Random Forest** with 300 trees and balanced class weights (`class_weight="balanced_subsample"`) to make up for how rare fraud is.

**4. Thresholds set on the validation set.** Instead of a fixed 0.5 threshold, each threshold is chosen on the validation set to reach a given share of legitimate customers flagged, then applied unchanged to the test set.

## Test results

On the test set, never seen by the model: **PR-AUC 0.972** (ROC-AUC 0.998).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/frodi_vs_disturbati_en_dark.png">
  <img alt="Frauds caught as the share of legitimate customers flagged grows: Random Forest with dynamic features, Random Forest with static features only, and the static rule. Flagging the same number of customers, the model catches 99.0% of frauds and the rule 64.3%." src="docs/img/frodi_vs_disturbati_en_light.png">
</picture>

The closer the curve is to the top left, the better: more frauds caught while bothering fewer customers. The curve is computed directly on the test set, while the thresholds in the table below are chosen on the validation set, so the values can differ by a few decimals (99.0% vs 98.9%).

| Setting | Frauds caught | Precision | Fraud amount covered | Legitimate flagged | False alarms per fraud |
|---|---|---|---|---|---|
| Static rule: night and amount > $200 | 64.3% | 27.2% | 83.1% | 1.02% | 2.68 |
| **Random Forest, 0.10% legitimate flagged** | **94.3%** | **87.6%** | **97.6%** | **0.08%** | **0.14** |
| Random Forest, 0.25% legitimate flagged | 97.8% | 70.8% | 99.6% | 0.24% | 0.41 |
| Random Forest, same legitimate flagged as the rule | 98.9% | 38.6% | 99.9% | 0.93% | 1.59 |

Flagging the same number of customers, the model catches **98.9% of frauds versus 64.3%** for the static rule. At the strictest threshold it still catches 94%, with about one false alarm for every 7 frauds.

## Extended test: six months later

The Kaggle dataset includes a second file, `fraudTest.csv`, with the transactions from 21 June to 31 December 2020: 555,719 transactions, 2,145 frauds (0.39%). We used it as an additional test **without retraining the model or changing the thresholds**: same model trained on 2019, same thresholds chosen on January-February 2020.

Result: **PR-AUC 0.952** (ROC-AUC 0.996), slightly below the 0.972 of the main test.

| Setting | Frauds caught | Precision | Fraud amount covered | Legitimate flagged | False alarms per fraud |
|---|---|---|---|---|---|
| Static rule: night and amount > $200 | 63.5% | 19.4% | 83.6% | 1.02% | 4.16 |
| **Random Forest, 0.10% legitimate flagged** | **92.1%** | **84.4%** | **96.7%** | **0.07%** | **0.19** |
| Random Forest, 0.25% legitimate flagged | 96.3% | 64.2% | 98.7% | 0.21% | 0.56 |
| Random Forest, same legitimate flagged as the rule | 98.3% | 28.9% | 99.8% | 0.94% | 2.46 |

The model holds up well over the six months after the main test, up to 10 months after the end of the validation data. Month by month, at the strictest threshold, it catches between 91% and 95% of frauds, except in **December (87.6%)**. That is the holiday shopping month: transactions double and legitimate customers make more purchases per day (a median of 7 in 24 hours instead of 4-5). Individual amounts stay normal, but 24-hour spending rises (for the top 1% of transactions it exceeds $2,300, versus about $1,600 in other months), and recent spending is exactly what the model relies on most. The share of legitimate customers flagged always stays below the 0.10% target, so the thresholds do not drift out of control. In production, the model should be retrained periodically and seasonal periods monitored.

## What the model looks at

The most important features describe the **card's recent spending**: the largest purchase in the last 24 hours (`max_amt_24h`), the amount spent in the last hour (`sum_amt_1h`) and in the last 24 hours (`sum_amt_24h`), followed by the transaction amount.

Median values show why:

| | Legitimate | Fraud |
|---|---|---|
| Transaction amount | $47 | $397 |
| Spent in the last hour | $54 | $805 |
| Spent in the last 24 hours | $234 | $2,242 |
| Transactions in the last 24 hours | 4 | 5 |

When a card is compromised, a few purchases follow within hours, each much larger than usual. The number of transactions barely changes; the amount spent explodes.

The dynamic features make the difference: the same Random Forest trained only on static features (amount, hour, category, customer data) drops to a PR-AUC of 0.915 and, at 0.25% of legitimate customers flagged, catches 89.8% of frauds instead of 97.8% (see [`modello.ipynb`](modello.ipynb)).

The full report, explaining the metrics and the feature importance, is in [`reports/random_forest_risultati.pdf`](reports/random_forest_risultati.pdf) (in Italian).

## Project structure

```
src/fraude_detection/
  features.py   builds the static and dynamic features
  model.py      time-based split, Random Forest, thresholds and metrics
  train.py      full pipeline: features, training, evaluation
  holdout.py    extended test on fraudTest.csv (Jun-Dec 2020)
  grafico.py    README chart (saved to docs/img/)
analisi.ipynb   first look at the dataset
modello.ipynb   training, static vs dynamic features, timeline of a compromised card
reports/        results report (PDF, in Italian)
```

Code comments and console output are in Italian.

## How to run it

You need [uv](https://docs.astral.sh/uv/) and Python 3.14.

1. Download the Kaggle dataset [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) and save its two files as `data/fraudTrain.csv` and `data/fraudTest.csv`. The dataset is synthetic (transactions simulated with the Sparkov generator, not real customer data) and released under CC0.
2. Run the pipeline, then the extended test:

   ```bash
   uv sync
   uv run python -m fraude_detection.train     # training and main test
   uv run python -m fraude_detection.holdout   # extended test on fraudTest.csv
   ```

The first run computes the features and caches them in `data/`; later runs reuse them. Training takes about 40 seconds and the model is saved to `models/random_forest.joblib`, where the extended test loads it from.

## Team

Built by a team of 6 people for the challenge organized by the Politecnico di Milano Career Service and Polimi Data Scientists (PMDS), where it placed second out of 10 teams.

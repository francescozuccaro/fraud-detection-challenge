# Fraud detection challenge

[Italiano](README.md) · **English**

A model that detects fraudulent credit card transactions, built for a team challenge organized by the **Politecnico di Milano Career Service** with **Polimi Data Scientists (PMDS)**, the association I am a member of. Our team of 6 presented this solution and **placed 2nd out of 10 teams**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/frodi_vs_disturbati_en_dark.png">
  <img alt="Frauds caught as the share of legitimate customers flagged grows: flagging the same number of customers, the model catches 99.0% of frauds and the static rule 64.3%." src="docs/img/frodi_vs_disturbati_en_light.png">
</picture>

## Results

- **PR-AUC 0.972** on the test set (March-June 2020), never seen by the model.
- Flagging the same number of legitimate customers, the model catches **98.9% of frauds**, versus 64.3% for a static rule (night and amount > $200).
- **It holds up over time:** on the following six months, without retraining, PR-AUC stays at 0.952.

## Approach

- **Time-based split:** the model learns from 2019 and is judged on 2020, because fraud comes in bursts and a random split would inflate the results.
- **Dynamic features:** besides the single transaction, the model sees the card's recent behaviour (spending in the last hour and last 24 hours, amount compared with the customer's habits).
- **Random Forest** with balanced class weights, because fraud is only 0.6% of transactions.
- **Alert thresholds chosen on the validation set**, based on how many legitimate customers we accept to bother.

All the details (tables, month-by-month test, most important features) are in the [PDF report](reports/random_forest_risultati.pdf) (in Italian).

## How to run it

You need [uv](https://docs.astral.sh/uv/). Download the [Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) dataset from Kaggle (synthetic, CC0 license) and put `fraudTrain.csv` and `fraudTest.csv` in `data/`. Then:

```bash
uv sync
uv run python -m fraude_detection.train     # training and test
uv run python -m fraude_detection.holdout   # test on the following six months
```

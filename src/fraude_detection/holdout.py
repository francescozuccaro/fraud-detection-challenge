"""Test esteso su fraudTest.csv (21 giu - 31 dic 2020), il secondo file del dataset Kaggle.

Il modello è quello addestrato sul 2019 da `train.py` e le soglie sono quelle scelte sulla
validazione (gen-feb 2020): nulla viene riaddestrato o ricalibrato. È quindi un secondo
test "fuori dal tempo", da 0 a 6 mesi dopo la fine del test principale.

Le feature dinamiche guardano la storia della carta: per calcolarle sulle prime transazioni
di fraudTest servono le transazioni precedenti, quindi i due file vengono uniti prima di
costruire le feature (le finestre guardano solo all'indietro: nessun dato futuro).

Uso:  uv run python -m fraude_detection.holdout   (dopo train.py)
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import build_features, load_raw
from .model import Split, evaluate, score, temporal_split, threshold_for_fpr
from .train import DATA, MODEL_PATH

DATA_TEST = Path("data/fraudTest.csv")
FEATURES_FULL_CACHE = Path("data/features_full.pkl")
MONTHLY_FPR = 0.001


def load_full_features(rebuild: bool = False) -> pd.DataFrame:
    """Feature calcolate su fraudTrain + fraudTest, con la colonna `holdout` (riga di fraudTest)."""
    if FEATURES_FULL_CACHE.exists() and not rebuild:
        return pd.read_pickle(FEATURES_FULL_CACHE)
    train_raw, test_raw = load_raw(DATA), load_raw(DATA_TEST)
    raw = pd.concat([train_raw.assign(holdout=False), test_raw.assign(holdout=True)], ignore_index=True)
    df = build_features(raw)
    df.to_pickle(FEATURES_FULL_CACHE)
    return df


def monthly(model, df_main_test: pd.DataFrame, df_holdout: pd.DataFrame, thr: float) -> pd.DataFrame:
    """PR-AUC e recall mese per mese, con la soglia fissata sulla validazione."""
    df = pd.concat([df_main_test, df_holdout])
    df = df.assign(score=score(model, df), month=df["trans_date_trans_time"].dt.to_period("M"))
    rows = {}
    for (is_holdout, month), g in df.groupby(["holdout", "month"]):
        y, s = g["is_fraud"].to_numpy(), g["score"].to_numpy()
        flagged = s >= thr
        rows[(str(month), "holdout" if is_holdout else "test")] = {
            "transazioni": len(g),
            "frodi": int(y.sum()),
            "PR_AUC": average_precision_score(y, s),
            "recall_%": 100 * (flagged & (y == 1)).sum() / y.sum(),
            "legit_disturbati_%": 100 * (flagged & (y == 0)).sum() / (y == 0).sum(),
        }
    return pd.DataFrame(rows).T


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    t0 = time.time()
    df = load_full_features()
    print(f"Feature pronte: {df.shape} in {time.time() - t0:.0f}s")

    main_split = temporal_split(df[~df["holdout"]])
    holdout = df[df["holdout"]]
    print(f"  holdout: {len(holdout):>9,} transazioni, {holdout['is_fraud'].sum():>5,} frodi "
          f"({holdout['is_fraud'].mean():.3%}), {holdout['trans_date_trans_time'].min():%d/%m/%Y} - "
          f"{holdout['trans_date_trans_time'].max():%d/%m/%Y}")

    model = joblib.load(MODEL_PATH)  # addestrato sul 2019 da train.py
    split = Split(train=main_split.train, valid=main_split.valid, test=holdout)

    table, summary = evaluate(model, split)
    print("\n=== Risultati sull'HOLDOUT (fraudTest.csv, giu-dic 2020) ===")
    for k, v in summary.items():
        print(f"  {k.replace('_test', '_holdout')}: {v:.4f}")
    print(table.to_string())

    y_val = split.valid["is_fraud"].to_numpy()
    thr = threshold_for_fpr(y_val, score(model, split.valid), MONTHLY_FPR)
    print(f"\n=== Mese per mese (soglia {thr:.3f}: {MONTHLY_FPR:.2%} legit disturbati in validazione) ===")
    print(monthly(model, main_split.test, holdout, thr).to_string(
        formatters={"transazioni": "{:,.0f}".format, "frodi": "{:,.0f}".format, "PR_AUC": "{:.4f}".format, "recall_%": "{:.1f}".format,
                    "legit_disturbati_%": "{:.3f}".format}))


if __name__ == "__main__":
    main()

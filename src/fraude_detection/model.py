"""Random Forest per fraud detection: split temporale, training, valutazione.

Split temporale (non casuale): le frodi arrivano a raffiche sulla stessa carta, quindi
uno split casuale metterebbe pezzi della stessa raffica in train e test e gonfierebbe
i risultati. Qui il modello impara dal passato e viene giudicato sul futuro.

    train  : 2019-01-01 -> 2019-12-31   (impara)
    valid  : 2020-01-01 -> 2020-02-29   (sceglie la soglia di allerta)
    test   : 2020-03-01 -> 2020-06-21   (giudizio finale, mai visto prima)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .features import FEATURES, NIGHT_HOURS

VALID_START = pd.Timestamp("2020-01-01")
TEST_START = pd.Timestamp("2020-03-01")

# soglie operative espresse come "% di clienti legittimi a cui chiediamo un controllo"
TARGET_FPR = [0.001, 0.0025, 0.005, 0.01]


@dataclass
class Split:
    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def temporal_split(df: pd.DataFrame) -> Split:
    t = df["trans_date_trans_time"]
    return Split(
        train=df[t < VALID_START],
        valid=df[(t >= VALID_START) & (t < TEST_START)],
        test=df[t >= TEST_START],
    )


def make_model(**overrides) -> RandomForestClassifier:
    params = dict(
        n_estimators=300,
        max_features="sqrt",
        min_samples_leaf=3,
        max_samples=0.5,          # ogni albero vede metà del train: più veloce, più diversità
        class_weight="balanced_subsample",  # compensa lo 0,6% di frodi
        n_jobs=-1,
        random_state=42,
    )
    params.update(overrides)
    return RandomForestClassifier(**params)


def train(df_train: pd.DataFrame, **overrides) -> RandomForestClassifier:
    model = make_model(**overrides)
    model.fit(df_train[FEATURES], df_train["is_fraud"])
    return model


def score(model: RandomForestClassifier, df: pd.DataFrame) -> np.ndarray:
    """Probabilità (score di rischio) che la transazione sia una frode."""
    return model.predict_proba(df[FEATURES])[:, 1]


def threshold_for_fpr(y: np.ndarray, s: np.ndarray, fpr: float) -> float:
    """Soglia tale che solo `fpr` delle transazioni legittime superi lo score."""
    legit_scores = np.sort(s[y == 0])
    return float(legit_scores[int(np.ceil((1 - fpr) * len(legit_scores))) - 1])


def flag_metrics(df: pd.DataFrame, flagged: np.ndarray) -> dict:
    """Metriche di business per un insieme di transazioni segnalate."""
    y = df["is_fraud"].to_numpy() == 1
    amt = df["amt"].to_numpy()
    tp, fp = (flagged & y).sum(), (flagged & ~y).sum()
    return {
        "flag_%": 100 * flagged.mean(),
        "recall_%": 100 * tp / y.sum(),
        "$_frode_coperti_%": 100 * amt[flagged & y].sum() / amt[y].sum(),
        "precision_%": 100 * tp / max(flagged.sum(), 1),
        "legit_disturbati_%": 100 * fp / (~y).sum(),
        "legit_disturbati": int(fp),
        "FP_per_frode": fp / max(tp, 1),
    }


def baseline_rule(df: pd.DataFrame) -> np.ndarray:
    """La regola statica da battere: notte (22-03) e importo > 200."""
    return (df["hour"].isin(NIGHT_HOURS) & (df["amt"] > 200)).to_numpy()


def evaluate(model: RandomForestClassifier, split: Split) -> tuple[pd.DataFrame, dict]:
    """Confronta RF e regola statica sul test, con soglie scelte sulla validazione."""
    s_val, s_test = score(model, split.valid), score(model, split.test)
    y_val, y_test = split.valid["is_fraud"].to_numpy(), split.test["is_fraud"].to_numpy()

    rows = {"Regola statica: notte & amt>200": flag_metrics(split.test, baseline_rule(split.test))}
    for fpr in TARGET_FPR:
        thr = threshold_for_fpr(y_val, s_val, fpr)
        rows[f"RF @ {fpr:.2%} legit disturbati (soglia {thr:.3f})"] = flag_metrics(split.test, s_test >= thr)

    # stessa % di legit disturbati della regola statica -> confronto alla pari
    base_fpr = rows["Regola statica: notte & amt>200"]["legit_disturbati_%"] / 100
    thr = threshold_for_fpr(y_val, s_val, base_fpr)
    rows["RF @ stessi legit disturbati della regola"] = flag_metrics(split.test, s_test >= thr)

    summary = {
        "PR_AUC_test": average_precision_score(y_test, s_test),
        "ROC_AUC_test": roc_auc_score(y_test, s_test),
        "PR_AUC_valid": average_precision_score(y_val, s_val),
    }
    return pd.DataFrame(rows).T.round(2), summary


def feature_importance(model: RandomForestClassifier) -> pd.Series:
    return pd.Series(model.feature_importances_, index=FEATURES).sort_values(ascending=False)

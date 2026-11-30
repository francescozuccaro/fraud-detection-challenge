"""Pipeline completa: feature -> split temporale -> Random Forest -> valutazione.

Uso:  uv run python -m fraude_detection.train
"""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd

from .features import build_features, load_raw
from .model import evaluate, feature_importance, temporal_split, train

DATA = Path("data/fraudTrain.csv")
FEATURES_CACHE = Path("data/features.pkl")
MODEL_PATH = Path("models/random_forest.joblib")


def load_features(rebuild: bool = False) -> pd.DataFrame:
    if FEATURES_CACHE.exists() and not rebuild:
        return pd.read_pickle(FEATURES_CACHE)
    df = build_features(load_raw(DATA))
    df.to_pickle(FEATURES_CACHE)
    return df


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)

    t0 = time.time()
    df = load_features()
    print(f"Feature pronte: {df.shape} in {time.time() - t0:.0f}s")

    split = temporal_split(df)
    for name, part in vars(split).items():
        print(f"  {name:5s}: {len(part):>9,} transazioni, {part['is_fraud'].sum():>5,} frodi "
              f"({part['is_fraud'].mean():.3%})")

    t0 = time.time()
    model = train(split.train)
    print(f"Random Forest addestrato in {time.time() - t0:.0f}s")

    table, summary = evaluate(model, split)
    print("\n=== Risultati sul TEST (mar-giu 2020, mai visto dal modello) ===")
    for k, v in summary.items():
        print(f"  {k}: {v:.4f}")
    print(table.to_string())

    print("\n=== Top 15 feature ===")
    print(feature_importance(model).head(15).round(4).to_string())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    print(f"\nModello salvato in {MODEL_PATH}")


if __name__ == "__main__":
    main()

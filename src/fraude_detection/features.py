"""Feature engineering per il modello di fraud detection.

Le feature sono "dinamiche": oltre ai dati statici della transazione (importo, ora,
categoria) descrivono come la transazione si confronta con il comportamento passato
della stessa carta (velocità, importo rispetto alle abitudini, categoria nuova, ...).

Regola anti-leakage: ogni feature di una transazione usa SOLO informazioni disponibili
al momento della transazione (transazioni precedenti della stessa carta + la
transazione corrente). Le etichette `is_fraud` non vengono mai usate per costruire
feature, perché in produzione arrivano giorni dopo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NIGHT_HOURS = [22, 23, 0, 1, 2, 3]
CATEGORIES = [
    "entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos",
    "health_fitness", "home", "kids_pets", "misc_net", "misc_pos", "personal_care",
    "shopping_net", "shopping_pos", "travel",
]
TIME_WINDOWS = ["1h", "24h", "7d"]

USECOLS = [
    "trans_date_trans_time", "cc_num", "category", "amt", "gender", "lat", "long",
    "city_pop", "dob", "trans_num", "unix_time", "merch_lat", "merch_long", "is_fraud",
]


def load_raw(path: str | Path = "data/fraudTrain.csv") -> pd.DataFrame:
    """Carica il CSV grezzo con solo le colonne utili."""
    return pd.read_csv(path, usecols=USECOLS, parse_dates=["trans_date_trans_time", "dob"])


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(h))


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Restituisce un DataFrame ordinato per (carta, tempo) con tutte le feature.

    Contiene anche le colonne di servizio `trans_date_trans_time`, `cc_num`, `amt`,
    `is_fraud` (non vanno date al modello: vedi `FEATURES`).
    """
    # NB: `unix_time` nel dataset non è coerente con `trans_date_trans_time` (offset di
    # anni, che varia di un giorno in alcune righe): usiamo solo la data come orologio.
    df = raw.sort_values(["cc_num", "trans_date_trans_time"], kind="stable").reset_index(drop=True)
    t = df["trans_date_trans_time"]
    df["_secs"] = (t - pd.Timestamp("2019-01-01")).dt.total_seconds()

    # --- statiche: transazione ---
    df["log_amt"] = np.log1p(df["amt"])
    df["hour"] = t.dt.hour
    df["is_night"] = df["hour"].isin(NIGHT_HOURS).astype(np.int8)
    df["dow"] = t.dt.dayofweek
    for c in CATEGORIES:
        df[f"cat_{c}"] = (df["category"] == c).astype(np.int8)

    # --- statiche: cliente ---
    df["age"] = (t - df["dob"]).dt.days / 365.25
    df["is_male"] = (df["gender"] == "M").astype(np.int8)
    df["log_city_pop"] = np.log1p(df["city_pop"])
    df["dist_km"] = _haversine_km(df["lat"], df["long"], df["merch_lat"], df["merch_long"])

    # --- dinamiche: storia della carta (escludono la transazione corrente) ---
    df["_amt2"] = df["amt"] ** 2
    g = df.groupby("cc_num", sort=False)
    n_prev = g.cumcount()  # quante transazioni la carta ha fatto prima di questa
    df["n_prev"] = n_prev
    cum_amt = g["amt"].cumsum() - df["amt"]
    cum_amt2 = g["_amt2"].cumsum() - df["_amt2"]
    with np.errstate(divide="ignore", invalid="ignore"):
        hist_mean = cum_amt / n_prev
        hist_var = cum_amt2 / n_prev - hist_mean**2
        hist_std = np.sqrt(np.clip(hist_var, 0, None))
        df["amt_vs_hist_mean"] = df["amt"] / hist_mean
        df["amt_zscore"] = (df["amt"] - hist_mean) / (hist_std + 1.0)
        df["hist_night_share"] = (g["is_night"].cumsum() - df["is_night"]) / n_prev

    # tempo dalla transazione precedente della stessa carta (ore)
    df["hours_since_prev"] = g["_secs"].diff() / 3600

    # categoria: quante volte la carta l'ha già usata, e che quota rappresenta
    n_prev_cat = df.groupby(["cc_num", "category"], sort=False).cumcount()
    df["is_new_category"] = (n_prev_cat == 0).astype(np.int8)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["hist_cat_share"] = n_prev_cat / n_prev

    # --- dinamiche: velocità (finestre temporali, includono la transazione corrente) ---
    ts = df.set_index("trans_date_trans_time")[["cc_num", "amt", "is_night"]]
    gts = ts.groupby("cc_num", sort=False)
    for w in TIME_WINDOWS:
        r = gts.rolling(w)
        df[f"n_{w}"] = r["amt"].count().to_numpy()
        df[f"sum_amt_{w}"] = r["amt"].sum().to_numpy()
    df["n_night_24h"] = gts.rolling("24h")["is_night"].sum().to_numpy()
    df["max_amt_24h"] = gts.rolling("24h")["amt"].max().to_numpy()

    # velocità di oggi rispetto al ritmo abituale della carta
    days_active = (df["_secs"] - g["_secs"].transform("min")) / 86400
    with np.errstate(divide="ignore", invalid="ignore"):
        daily_rate = n_prev / days_active
        df["n_24h_vs_usual"] = df["n_24h"] / daily_rate
        df["sum_24h_vs_hist_mean"] = df["sum_amt_24h"] / hist_mean

    # carte senza storia (prime transazioni): valori mancanti -> -1 (il RF li separa)
    df[FEATURES] = df[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(-1)
    return df.drop(columns=["_amt2", "_secs"])


FEATURES: list[str] = (
    ["amt", "log_amt", "hour", "is_night", "dow"]
    + [f"cat_{c}" for c in CATEGORIES]
    + ["age", "is_male", "log_city_pop", "dist_km"]
    + ["n_prev", "amt_vs_hist_mean", "amt_zscore", "hist_night_share", "hours_since_prev",
       "is_new_category", "hist_cat_share"]
    + [f"n_{w}" for w in TIME_WINDOWS]
    + [f"sum_amt_{w}" for w in TIME_WINDOWS]
    + ["n_night_24h", "max_amt_24h", "n_24h_vs_usual", "sum_24h_vs_hist_mean"]
)

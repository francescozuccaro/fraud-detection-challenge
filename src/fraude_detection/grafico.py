"""Grafico del README: frodi intercettate vs clienti legittimi segnalati, sul test set.

Confronta il Random Forest finale, lo stesso Random Forest con sole feature statiche e la
regola statica (notte e importo > 200). Genera 4 PNG in `docs/img/`: italiano e inglese,
tema chiaro e scuro (il README sceglie quello giusto con <picture>).

Uso:  uv run python -m fraude_detection.grafico   (dopo train.py)
"""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import roc_curve

from .features import CATEGORIES
from .model import baseline_rule, make_model, score, temporal_split
from .train import MODEL_PATH, load_features

OUT_DIR = Path("docs/img")
X_MAX = 1.5  # % di legittimi segnalati mostrati sull'asse x

STATIC = (["amt", "log_amt", "hour", "is_night", "dow"] + [f"cat_{c}" for c in CATEGORIES]
          + ["age", "is_male", "log_city_pop", "dist_km"])

THEMES = {
    "light": dict(text="#191919", muted="#666666", grid="#e5e5e5",
                  ours="#257de0", static="#f47230", rule="#666666"),
    "dark": dict(text="#efefef", muted="#9c9c9c", grid="#30363d",
                 ours="#338ced", static="#e76624", rule="#9c9c9c"),
}

TEXT = {
    "it": dict(
        title="Frodi intercettate a parità di clienti disturbati",
        subtitle="Test set, marzo-giugno 2020 (mai visto dal modello)",
        x="Clienti legittimi segnalati",
        y="Frodi intercettate",
        ours="Random Forest (feature dinamiche)",
        static="Random Forest (solo feature statiche)",
        rule="Regola statica: notte e importo > 200 $",
        dec=",",
    ),
    "en": dict(
        title="Frauds caught for the same number of customers bothered",
        subtitle="Test set, March-June 2020 (never seen by the model)",
        x="Legitimate customers flagged",
        y="Frauds caught",
        ours="Random Forest (dynamic features)",
        static="Random Forest (static features only)",
        rule="Static rule: night and amount > $200",
        dec=".",
    ),
}


def curve(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fpr, tpr, _ = roc_curve(y, s)
    keep = fpr <= X_MAX / 100 + 1e-9
    return 100 * fpr[keep], 100 * tpr[keep]


def pct(dec: str, digits: int):
    return FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", dec) + "%")


def draw(curves: dict, rule_xy: tuple[float, float], lang: str, theme: str) -> Path:
    t, c = TEXT[lang], THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    (xo, yo), (xs, ys) = curves["ours"], curves["static"]
    ax.plot(xo, yo, color=c["ours"], lw=2, label=t["ours"], solid_capstyle="round", zorder=3)
    ax.plot(xs, ys, color=c["static"], lw=2, label=t["static"], solid_capstyle="round")
    rx, ry = rule_xy
    ax.scatter([rx], [ry], s=70, color=c["rule"], zorder=4, label=t["rule"], edgecolors="none")

    # confronto a parità di clienti segnalati: stessa x della regola
    y_at_rule = float(np.interp(rx, xo, yo))
    ax.scatter([rx], [y_at_rule], s=70, color=c["ours"], zorder=4, edgecolors="none")
    ax.plot([rx, rx], [ry + 2, y_at_rule - 2], color=c["muted"], lw=1, ls=(0, (2, 2)))
    fmt = lambda v: f"{v:.1f}".replace(".", t["dec"]) + "%"
    ax.annotate(fmt(y_at_rule), (rx, y_at_rule), xytext=(8, 6), textcoords="offset points",
                color=c["text"], fontsize=11, fontweight="bold")
    ax.annotate(fmt(ry), (rx, ry), xytext=(8, -4), textcoords="offset points",
                color=c["text"], fontsize=11, fontweight="bold", va="top")

    ax.set_xlim(0, X_MAX)
    ax.set_ylim(40, 101)
    ax.set_xticks(np.arange(0, X_MAX + 0.01, 0.25))
    ax.xaxis.set_major_formatter(pct(t["dec"], 2))
    ax.yaxis.set_major_formatter(pct(t["dec"], 0))
    ax.set_xlabel(t["x"], color=c["muted"])
    ax.set_ylabel(t["y"], color=c["muted"])
    ax.grid(axis="y", color=c["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(c["grid"])
    ax.tick_params(colors=c["muted"], length=0, pad=6)

    fig.text(0.1, 0.95, t["title"], color=c["text"], fontsize=14, fontweight="bold")
    fig.text(0.1, 0.905, t["subtitle"], color=c["muted"], fontsize=10.5)
    leg = ax.legend(loc="lower right", frameon=False, fontsize=10, labelcolor=c["text"],
                    handlelength=1.6, borderaxespad=0.2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.subplots_adjust(left=0.1, right=0.97, top=0.85, bottom=0.12)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"frodi_vs_disturbati_{lang}_{theme}.png"
    fig.savefig(out, transparent=True)
    plt.close(fig)
    return out


def main() -> None:
    df = load_features()
    split = temporal_split(df)
    y = split.test["is_fraud"].to_numpy()

    model = joblib.load(MODEL_PATH)
    static_model = make_model().fit(split.train[STATIC], split.train["is_fraud"])
    curves = {
        "ours": curve(y, score(model, split.test)),
        "static": curve(y, static_model.predict_proba(split.test[STATIC])[:, 1]),
    }

    flagged = baseline_rule(split.test)
    rule_xy = (100 * (flagged & (y == 0)).sum() / (y == 0).sum(),
               100 * (flagged & (y == 1)).sum() / y.sum())

    for lang in TEXT:
        for theme in THEMES:
            print("salvato", draw(curves, rule_xy, lang, theme))


if __name__ == "__main__":
    main()

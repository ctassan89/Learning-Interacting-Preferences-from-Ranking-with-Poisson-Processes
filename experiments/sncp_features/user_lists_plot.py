"""Figure for user_lists.py: three held-out users, and hits per user against lists simulated from the model.

    python -m experiments.sncp_features.user_lists_plot
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.sncp_features.features import CLEAN, OUT

INK, SOFT, BLUE, ORANGE, BG = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834", "#fcfcfb"


def main():
    z = np.load(OUT / "user_lists.npz")
    test, r, n, sims = z["test"], z["rank_model"], z["n_train"], z["sims"]
    ids = np.load(OUT / "B_full_6_long.npz")["movieId"]
    title = pd.read_csv(CLEAN).set_index("movieId").loc[ids].title.to_numpy()
    R = np.where(test >= 0, r[test], np.nan)
    m = np.nanmedian(R, 1)
    order = np.argsort(m)
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "xtick.color": SOFT,
            "ytick.color": INK,
        }
    )
    fig, ax = plt.subplots(2, 2, figsize=(17, 11), facecolor=BG)
    names = [
        "Utente dai gusti comuni",
        "Utente nella media",
        "Utente dai gusti particolari",
    ]
    for a in ax.ravel():
        a.set_facecolor(BG)
        a.tick_params(length=0)
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
    for a, q, name in zip(ax.ravel(), (0.1, 0.5, 0.9), names):
        t = test[order[int(q * (len(m) - 1))]]
        t = t[t >= 0]
        a.axvspan(1, 100, color="#e9e8e4", lw=0)
        for i, j in enumerate(t):
            a.scatter(
                r[j],
                i,
                s=70,
                facecolor=BLUE if n[j] else BG,
                edgecolor=BLUE,
                lw=2,
                zorder=3,
            )
            a.annotate(
                f"{r[j]}°",
                (r[j], i),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
            )
        a.set_xscale("log")
        a.set_xlim(1, 20000)
        a.set_ylim(len(t) - 0.5, -0.5)
        a.set_yticks(
            range(len(t)),
            [f"{title[j][:38]}  {i + 1}" for i, j in enumerate(t)],
            fontsize=9,
        )
        a.set_xticks([1, 10, 100, 1000, 9025], ["1°", "10°", "100°", "1000°", "ultimo"])
        a.set_xlabel(
            "posizione del film nella classifica del modello (grigio: primi 100)"
        )
        a.set_title(
            f"{name}: {(r[t] <= 100).sum()} film su {len(t)} nei primi 100",
            loc="left",
            fontsize=12,
        )
    a = ax[0, 0]
    a.scatter([], [], s=70, color=BLUE, label="film già visto nel training")
    a.scatter([], [], s=70, facecolor=BG, edgecolor=BLUE, lw=2, label="film mai visto")
    a.legend(fontsize=9, frameon=False, loc="upper right")
    a = ax[1, 1]
    real = np.bincount(np.nansum(R <= 100, 1).astype(int), minlength=11) / len(R) * 100
    sim = (
        np.bincount(np.nansum(sims <= 100, 1).astype(int), minlength=11)
        / len(sims)
        * 100
    )
    k = np.arange(11)
    a.bar(k - 0.2, real, 0.36, color=BLUE, label="134 utenti veri")
    a.bar(k + 0.2, sim, 0.36, color=ORANGE, label="utenti simulati dal modello")
    a.set_xticks(k)
    a.set_yticks([0, 10, 20, 30])
    a.grid(axis="y", color="#e1e0d9", lw=0.8)
    a.set_axisbelow(True)
    a.set_xlabel("quanti dei suoi 10 film sono nei primi 100 del modello")
    a.set_ylabel("% di utenti")
    a.legend(fontsize=10, frameon=False)
    a.set_title(
        "Gli utenti veri sono più diversi fra loro di quanto il modello creda",
        loc="left",
        fontsize=12,
    )
    fig.suptitle(
        "Il modello B riesce a prevedere la lista di un utente mai visto?",
        x=0.01,
        ha="left",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(OUT / "user_lists.png", dpi=110, facecolor=BG)


if __name__ == "__main__":
    main()

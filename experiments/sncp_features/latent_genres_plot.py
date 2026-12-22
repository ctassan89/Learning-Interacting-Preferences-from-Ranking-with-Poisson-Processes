"""Figure of the ten largest latent genres (reads latent_genres.csv / .npz). Names are ours, not the model's.

    python -m experiments.sncp_features.latent_genres_plot
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from experiments.sncp_features.features import OUT

NAMES = {
    10: "Film noti, soprattutto anni '80",
    2: "Sfondo: quasi tutto il catalogo",
    8: "Thriller e fantascienza con cast famosi",
    11: "Drammi e commedie anni '90",
    14: "Avventura e fantascienza classica",
    15: "Fantasy e azione, film lunghi",
    16: "Drammi criminali",
    1: "Crime e thriller",
    18: "Commedie leggere",
    5: "Animazione e famiglia",
}
SHOW = [
    "Drama",
    "Comedy",
    "Romance",
    "Thriller",
    "Crime",
    "Action",
    "Adventure",
    "Science Fiction",
    "Fantasy",
    "Family",
    "Animation",
]
INK, SOFT, BLUE = "#0b0b0b", "#52514e", "#2a78d6"


def main():
    d = pd.read_csv(OUT / "latent_genres.csv").head(10).reset_index(drop=True)
    if set(d.mother) != set(NAMES):
        raise SystemExit("the mothers changed: rename them before plotting")
    K = np.load(OUT / "latent_genres.npz")["kernel"].astype(float)
    f = np.load(OUT / "features.npz")
    vocab = [str(g) for g in f["genres"]]
    cols = [vocab.index(g) for g in SHOW]
    P = np.array([(K[m] / K[m].sum()) @ f["G"] for m in d.mother])[:, cols]
    P = np.vstack([P, f["G"].mean(0)[cols]])
    y = np.arange(len(d))
    plt.rcParams.update(
        {
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "xtick.color": SOFT,
            "ytick.color": INK,
        }
    )
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(19, 9),
        gridspec_kw=dict(width_ratios=[2.6, 5, 1.7]),
        facecolor="#fcfcfb",
    )
    for a in ax:
        a.set_facecolor("#fcfcfb")
        a.set_ylim(10.5, -0.5)
        a.tick_params(length=0)
        for s in a.spines.values():
            s.set_visible(False)
    a = ax[0]
    a.barh(y, d.share * 100, height=0.4, color=BLUE)
    a.hlines(y, d.lo * 100, d.hi * 100, color=INK, lw=1)
    for i, r in d.iterrows():
        a.text(r.hi * 100 + 1, i, f"{r.share:.0%}", va="center", fontsize=10)
    a.set_yticks(y, [""] * 10)
    for i, r in d.iterrows():
        a.text(
            -1.5,
            i - 0.12,
            NAMES[r.mother],
            ha="right",
            va="center",
            fontsize=11,
            weight="bold",
        )
        t = [s[:30] for s in r.films.split(" | ")[:3]]
        a.text(
            -1.5, i + 0.2, ", ".join(t), ha="right", va="center", fontsize=8, color=SOFT
        )
    a.set_xlim(0, 50)
    a.set_xlabel("% della popolarità attesa totale (linea: 90% a posteriori)")
    a.set_title("Quanto pesa", loc="left", fontsize=12)
    a = ax[1]
    cm = LinearSegmentedColormap.from_list(
        "b", ["#f3f7fc", "#86b6ef", "#2a78d6", "#0d366b"]
    )
    a.imshow(P, cmap=cm, vmin=0, vmax=0.8, aspect="auto")
    for i in range(P.shape[0]):
        for j in range(P.shape[1]):
            a.text(
                j,
                i,
                f"{P[i, j] * 100:.0f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if P[i, j] > 0.42 else INK,
            )
    a.axhline(9.5, color="#fcfcfb", lw=6)
    a.set_xticks(range(len(SHOW)), SHOW, rotation=30, ha="right")
    a.set_yticks([10], ["catalogo"])
    a.set_title(
        "Di che generi è fatto (% dei suoi film con quel genere)",
        loc="left",
        fontsize=12,
    )
    a = ax[2]
    pr = d[[f"present_c{c}" for c in range(4)]].to_numpy() * 100
    a.axvspan(80, 100, color="#e9e8e4", lw=0)
    a.hlines(y, pr.min(1), pr.max(1), color=BLUE, lw=2, alpha=0.4)
    for c in range(4):
        a.scatter(pr[:, c], y, s=45, color=BLUE, edgecolor="#fcfcfb", lw=1)
    a.set_yticks([])
    a.set_xlim(0, 104)
    a.set_xlabel(
        "% dei campioni in cui si ritrova\n(un punto per catena; grigio: oltre 80%)"
    )
    a.set_title("Quanto è stabile", loc="left", fontsize=12)
    fig.suptitle(
        "I 10 generi latenti più grandi di B (nomi scelti da noi guardando i film)",
        x=0.01,
        ha="left",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(
        OUT / "latent_genres.png",
        dpi=110,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
    )


if __name__ == "__main__":
    main()

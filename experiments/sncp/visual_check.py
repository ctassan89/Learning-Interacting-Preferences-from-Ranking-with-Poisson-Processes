"""Does it work? One figure with five checks of the SNCP model on the real lists.

Reads
  results/sncp/predictive/scores.csv, predictions.npz   (python -m experiments.sncp.predictive --maps new old --shuffles 5)
  results/sncp/real_weighted_tsne/posterior.npz, films.csv   (real_data --step fit on the new map)
  results/dimensionality_reduction/weighted_tsne/film_space_2d.csv
Writes results/sncp/predictive/does_it_work.png

Panels
  A  held-out users: films grouped by predicted weight -> how many held-out lists contain them
  B  films in no training list: predicted weight of those that later appear vs those that do not
  C  does the map matter? AUC of B for the base model, maps with shuffled positions, old and new map
  D  the same for the log score of the held-out lists
  E  posterior predictive check: lists simulated from the posterior vs the real lists
  F  the map: eta, and where the new films that later appear sit

    python -m experiments.sncp.visual_check
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.sncp.real_data import load

PRED = Path("results/sncp/predictive")
FIT = Path("results/sncp/real_weighted_tsne")
MAP = Path("results/dimensionality_reduction/weighted_tsne/film_space_2d.csv")
NEW, OLD, BASE = "SNCP, new map", "SNCP, old map", "base model, alpha 300"
C_NEW, C_OLD, C_BASE, C_SHUF = "#D1495B", "#EDAE49", "#00798C", "#9A9A9A"
N_SIM = 60  # posterior draws for the predictive check


def panel_calibration(ax, p, n_test, models):
    """Films in 10 groups of predicted weight (equal size, by the new-map SNCP) -> mean held-out lists."""
    for label, color in [(NEW, C_NEW), (BASE, C_BASE)]:
        q = p[models.index(label)]
        bins = np.quantile(q, np.linspace(0, 1, 11))
        g = np.clip(np.searchsorted(bins, q, side="right") - 1, 0, 9)
        mean = [n_test[g == k].mean() for k in range(10)]
        ax.plot(
            range(1, 11), mean, "o-", color=color, label=label.replace("alpha", "α =")
        )
    ax.set_yscale("log")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("predicted weight, decile (1 = lowest, 10 = highest)")
    ax.set_ylabel("mean number of held-out lists per film")
    ax.set_title(
        "A. Do the films predicted as liked appear\nin the lists of NEW users?",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=8, frameon=False)


def panel_new_films(ax, p, n_train, n_test, models):
    unseen = n_train == 0
    q = np.log10(p[models.index(NEW)][unseen])
    hit = n_test[unseen] > 0
    bins = np.linspace(q.min(), q.max(), 40)
    ax.hist(
        q[~hit],
        bins=bins,
        density=True,
        color=C_SHUF,
        alpha=0.6,
        label=f"never appear ({(~hit).sum()})",
    )
    ax.hist(
        q[hit],
        bins=bins,
        density=True,
        color=C_NEW,
        alpha=0.6,
        label=f"appear in held-out lists ({hit.sum()})",
    )
    ax.axvline(np.median(q[~hit]), color=C_SHUF, lw=1.5, ls="--")
    ax.axvline(np.median(q[hit]), color=C_NEW, lw=1.5, ls="--")
    ax.set_xlabel("log10 predicted weight (SNCP, new map)")
    ax.set_ylabel("density")
    auc = roc_auc_score(hit, q)
    ax.set_title(
        f"B. Films in NO training list: does the map spot\nthe ones that will be liked? AUC {auc:.3f}",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=8, frameon=False)


def dot_panel(ax, scores, column, xlabel, title, ref=None):
    shuf = scores[scores.model.str.startswith("SNCP, shuffled")][column].to_numpy()
    rows = [
        ("base model", scores.loc[scores.model == BASE, column].iloc[0], C_BASE),
        ("old map", scores.loc[scores.model == OLD, column].iloc[0], C_OLD),
        ("new map", scores.loc[scores.model == NEW, column].iloc[0], C_NEW),
    ]
    ax.scatter(
        shuf, np.full(len(shuf), 1), color=C_SHUF, s=50, zorder=3, label="shuffled maps"
    )
    if len(shuf):
        ax.hlines(1, shuf.min(), shuf.max(), color=C_SHUF, lw=6, alpha=0.3)
    for y, (name, v, c) in zip([0, 2, 3], rows):
        ax.scatter([v], [y], color=c, s=70, zorder=3)
    ax.set_yticks(
        [0, 1, 2, 3],
        ["base model", f"shuffled maps ({len(shuf)})", "old map", "new map"],
    )
    if ref is not None:
        ax.axvline(ref, color="black", lw=0.8, ls=":")
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", fontsize=10)
    ax.grid(axis="x", alpha=0.3)


def simulate_stats(P, n_lists, m, rng):
    """Distinct films, largest count, films in exactly one list for n_lists top-m lists drawn from p."""
    logp = np.log(np.maximum(P, 1e-300))
    out = []
    for lp in logp:
        top = np.argpartition(
            lp[None, :] + rng.gumbel(size=(n_lists, len(lp))), -m, axis=1
        )[:, -m:]
        c = np.bincount(top.ravel(), minlength=len(lp))
        out.append(((c > 0).sum(), c.max(), (c == 1).sum()))
    return np.array(out)


def panel_ppc(ax, data):
    z = np.load(FIT / "posterior.npz")
    P = z["p"].reshape(-1, z["p"].shape[-1]).astype(float)
    rng = np.random.default_rng(7)
    P = P[rng.choice(len(P), N_SIM, replace=False)]
    sim = simulate_stats(P, data.N, data.m, rng)
    c = np.bincount(data.lists[data.lists >= 0], minlength=data.J)
    obs = np.array([(c > 0).sum(), c.max(), (c == 1).sum()])
    names = [
        f"distinct films\n(real {obs[0]})",
        f"most frequent film\n(real {obs[1]} lists)",
        f"films in one list\n(real {obs[2]})",
    ]
    ax.boxplot(
        sim / obs,
        tick_labels=names,
        widths=0.5,
        patch_artist=True,
        boxprops=dict(facecolor="#F3D9DC", color=C_NEW),
        medianprops=dict(color=C_NEW),
    )
    ax.axhline(1, color="black", lw=1)
    ax.text(3.45, 1.0, "real", va="center", fontsize=8)
    ax.set_ylabel("simulated / real")
    ax.set_title(
        "E. Do lists simulated from the model look like\nthe real ones? (1 = same as the data)",
        loc="left",
        fontsize=10,
    )


def panel_map(ax, n_train, n_test):
    pos = pd.read_csv(MAP)
    films = pd.read_csv(FIT / "films.csv").set_index("movieId").loc[pos.movieId]
    eta = films.eta_share.to_numpy() * len(pos)
    order = np.argsort(eta)
    sc = ax.scatter(
        pos.x.to_numpy()[order],
        pos.y.to_numpy()[order],
        c=eta[order],
        s=2,
        cmap="viridis",
        norm=plt.matplotlib.colors.LogNorm(vmin=0.4, vmax=4),
        lw=0,
    )
    plt.colorbar(sc, ax=ax, shrink=0.8, label="η / mean over films")
    new_hit = (n_train == 0) & (n_test > 0)
    ax.scatter(
        pos.x[new_hit],
        pos.y[new_hit],
        marker="x",
        s=14,
        color=C_NEW,
        lw=0.9,
        label=f"films in no training list that\nappear in held-out lists ({new_hit.sum()})",
    )
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(
        "F. The map: η (expected worth) and where the\nnew films that were liked sit",
        loc="left",
        fontsize=10,
    )


def main():
    scores = pd.read_csv(PRED / "scores.csv")
    z = np.load(PRED / "predictions.npz", allow_pickle=True)
    models, p = list(z["models"]), z["p_mean"]
    n_train, n_test = z["n_train"], z["n_test"]
    _, data, _, _ = load(positions_path=MAP)
    assert (pd.read_csv(MAP).movieId.to_numpy() == z["movieId"]).all()

    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    panel_calibration(axes[0, 0], p, n_test, models)
    panel_new_films(axes[0, 1], p, n_train, n_test, models)
    dot_panel(
        axes[0, 2],
        scores,
        "new_film_auc",
        "AUC on films in no training list (0.5 = chance)",
        "C. Does the map matter? A map with shuffled\npositions carries no information",
        ref=0.5,
    )
    base_ls = scores.loc[scores.model == BASE, "log_score"].iloc[0]
    scores = scores.assign(gain=scores.log_score - base_ls)
    dot_panel(
        axes[1, 0],
        scores,
        "gain",
        "log score per held-out list, minus the base model (higher = better)",
        "D. How much more probable are the real lists\nof new users than under the base model?",
        ref=0,
    )
    panel_ppc(axes[1, 1], data)
    panel_map(axes[1, 2], n_train, n_test)
    fig.suptitle(
        f"Does the SNCP model work? Fitted on {int((~z['is_test']).sum())} users, judged on "
        f"{int(z['is_test'].sum())} held-out users (E, F: fit on all users)",
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(PRED / "does_it_work.png", dpi=130)
    print("written", PRED / "does_it_work.png")


if __name__ == "__main__":
    main()

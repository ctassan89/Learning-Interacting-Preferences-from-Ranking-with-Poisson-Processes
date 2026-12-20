"""2D film space from the re-weighted feature matrix, with openTSNE (R4 project).

Input   data/processed/ (feature matrix, catalogue, lists) and results/weight_search/best_weights.json
        (block weights from scripts/weight_search.py: neighbours share genre and popularity).
Method  weighted feature matrix -> PCA 50 -> openTSNE 2D. t-SNE keeps the neighbourhoods, which is what
        the Gaussian kernels of the SNCP model use; distances between far-apart islands carry no meaning.
        Plain t-SNE breaks the map into many small islands with empty space between them, where the
        mothers of the SNCP model can park. Two settings give fewer, larger islands:
          perplexity   larger neighbourhoods (multiscale = mix of a small and a large perplexity);
          exaggeration > 1 pulls neighbours together for the whole run, so groups merge into larger
                       regions (exaggeration 1 = standard t-SNE; about 4 looks like UMAP).
        Every setting of GRID is scored on TRAIN films with the two scores of weight_search.py (pop:
        neighbours tell how much a film is liked; genre: neighbours share its genres) and with the number
        of islands (HDBSCAN clusters with at least MIN_ISLAND films). Choice: the fewest islands among the
        settings whose train pop is at least POP_KEEP times the best one. HELD-OUT scores are only reported.
        The map is fitted on all films: it uses only metadata, never the lists.
Output  results/dimensionality_reduction/weighted_tsne/
          film_space_2d.csv   movieId, title, genres, x, y   (the format read by experiments/sncp/real_data.py)
          settings_scores.csv scores of every setting tried
          map_genre.png, map_popularity.png

USAGE (repository root)
    python scripts/make_film_space_2d.py                                  # PCA 50 -> openTSNE
    python scripts/make_film_space_2d.py --setting "perp 100, exag 1"     # the map used by the SNCP run
    python scripts/make_film_space_2d.py --embedding AE_W --exag1-only    # autoencoder latent -> openTSNE
    python -m experiments.sncp.real_data ...   with POSITIONS pointing to the new film_space_2d.csv
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openTSNE import TSNE, affinity, initialization
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weight_search as ws  # noqa: E402

OUT = ws.REPO / "results" / "dimensionality_reduction" / "weighted_tsne"
# (perplexity, exaggeration); a tuple of perplexities = multiscale affinities
GRID = [
    (30, 1),
    (100, 1),
    (300, 1),
    (30, 2),
    (100, 2),
    (300, 2),
    (30, 4),
    (100, 4),
    ((30, 300), 1),
    ((30, 300), 2),
]
MIN_ISLAND = 90  # an island has at least 1% of the films
POP_KEEP = 0.95
SEED = ws.SEED
MAIN_GENRES = [
    "Drama",
    "Comedy",
    "Action",
    "Thriller",
    "Horror",
    "Romance",
    "Animation",
    "Documentary",
    "Science Fiction",
    "Crime",
    "Adventure",
    "War",
]


def tsne(Zp, perplexity, exaggeration):
    """openTSNE on the PCA scores Zp; perplexity a number or a tuple (multiscale)."""
    if isinstance(perplexity, tuple):
        aff = affinity.Multiscale(
            Zp, perplexities=list(perplexity), n_jobs=-1, random_state=SEED
        )
    else:
        aff = affinity.PerplexityBasedNN(
            Zp, perplexity=perplexity, n_jobs=-1, random_state=SEED
        )
    init = initialization.pca(Zp, random_state=SEED)
    emb = TSNE(exaggeration=exaggeration, n_jobs=-1, random_state=SEED).fit(
        affinities=aff, initialization=init
    )
    return np.asarray(emb)


def n_islands(Y):
    """Number of HDBSCAN clusters with at least MIN_ISLAND films, and the share of films in none."""
    lab = HDBSCAN(min_cluster_size=MIN_ISLAND, copy=True).fit_predict(Y)
    return int(lab.max() + 1), float((lab < 0).mean())


def label(p, e):
    p = "+".join(map(str, p)) if isinstance(p, tuple) else str(p)
    return f"perp {p}, exag {e}"


def first_main_genre(s):
    gs = [g for g in str(s).split("|") if g]
    for g in gs:
        if g in MAIN_GENRES:
            return g
    return "other"


def plot_maps(Y, cat, clean, logn):
    genre = clean.genres.apply(first_main_genre).to_numpy()
    fig, ax = plt.subplots(figsize=(11, 9))
    cmap = plt.get_cmap("tab20")
    for i, g in enumerate(MAIN_GENRES + ["other"]):
        sel = genre == g
        ax.scatter(
            *Y[sel].T,
            s=3,
            color="lightgrey" if g == "other" else cmap(i),
            label=g,
            alpha=0.8,
        )
    ax.legend(markerscale=4, fontsize=8, ncol=2)
    ax.set(
        title="Film space (weighted features + t-SNE): first main genre",
        xticks=[],
        yticks=[],
    )
    fig.tight_layout()
    fig.savefig(OUT / "map_genre.png", dpi=160)
    plt.close(fig)

    n = np.expm1(logn).sum(0)  # lists of both halves
    order = np.argsort(n)
    fig, ax = plt.subplots(figsize=(11, 9))
    sc = ax.scatter(
        *Y[order].T,
        c=np.log1p(n[order]),
        s=np.where(n[order] > 0, 6, 2),
        cmap="viridis",
    )
    fig.colorbar(sc, ax=ax, label="log(1 + number of lists containing the film)")
    for title in [
        "The Shawshank Redemption",
        "Pulp Fiction",
        "Star Wars",
        "Toy Story",
        "The Godfather",
        "Titanic",
        "The Shining",
        "Forrest Gump",
    ]:
        idx = np.flatnonzero(cat.title.values == title)
        if len(idx):
            ax.annotate(
                title, Y[idx[0]], fontsize=8, xytext=(5, 5), textcoords="offset points"
            )
    ax.set(
        title="Film space: popularity in the users' lists (evaluation only, not used to build the map)",
        xticks=[],
        yticks=[],
    )
    fig.tight_layout()
    fig.savefig(OUT / "map_popularity.png", dpi=160)
    plt.close(fig)


def load_ae_embedding(name, cat):
    """Latent coordinates of an autoencoder run (results/dimensionality_reduction/<name>), catalogue order."""
    folder = ws.REPO / "results" / "dimensionality_reduction" / name
    pos = {m: i for i, m in enumerate(cat.movieId)}
    Z = None
    for split in ["train", "val", "heldout"]:
        z = np.load(folder / f"embeddings_{split}.npz")
        if Z is None:
            Z = np.full((len(cat), z["embeddings"].shape[1]), np.nan, dtype=np.float32)
        Z[[pos[m] for m in z["movieId"]]] = z["embeddings"]
    assert not np.isnan(Z).any(), f"{name}: some films have no embedding"
    return Z


def map_file(name):
    return OUT / f"map_{name.replace(', ', '_').replace(' ', '')}.npy"


def write_choice(Y, best, embedding=None):
    """film_space_2d.csv, settings.json and the two maps for the chosen setting."""
    cat, clean, _, _, lists = ws.load_data()
    weights = json.loads((ws.OUT / "best_weights.json").read_text())
    out = pd.DataFrame(
        {
            "movieId": cat.movieId,
            "title": cat.title,
            "genres": cat.genres,
            "x": Y[:, 0],
            "y": Y[:, 1],
        }
    )
    out.to_csv(OUT / "film_space_2d.csv", index=False)
    (OUT / "settings.json").write_text(
        json.dumps(
            {
                "weights": weights,
                "tsne": best,
                "seed": SEED,
                "input": embedding or "PCA 50",
            },
            indent=2,
        )
    )
    plot_maps(Y, cat, clean, ws.list_counts(lists, cat))
    print(f"chosen: {best}; written:", *sorted(p.name for p in OUT.iterdir()))


def main(embedding=None, grid=GRID, setting=None):
    """embedding: None = PCA 50 of the re-weighted matrix; or the name of an autoencoder run (e.g. AE_W),
    whose latent coordinates replace the PCA scores. Outputs go to weighted_tsne[_<embedding>].
    setting: force this setting (e.g. "perp 100, exag 1") instead of the automatic choice; if its map was
    already computed (map_*.npy) it is reused and nothing else is run."""
    global OUT
    if embedding:
        OUT = OUT.with_name(f"weighted_tsne_{embedding}")
    OUT.mkdir(parents=True, exist_ok=True)
    if setting and map_file(setting).exists():
        write_choice(np.load(map_file(setting)), setting, embedding)
        return
    cat, clean, X, meta, lists = ws.load_data()
    blocks = ws.build_blocks(X, meta, clean, cat)
    weights = json.loads((ws.OUT / "best_weights.json").read_text())
    names = [b for b in blocks if b in weights]
    missing = [b for b in blocks if b not in weights]
    assert not missing, f"blocks without a weight: {missing} (re-run weight_search.py)"
    logn = ws.list_counts(lists, cat)
    scorer = ws.Scorer(blocks, names, cat, logn, ws.genre_sets(clean))
    Z = scorer.matrix(weights)
    hd = scorer.evaluate(weights), scorer.evaluate(weights, held_out=True)
    print(
        f"high-dimensional: train pop {hd[0][0]:.4f} genre {hd[0][1]:.4f} | "
        f"held-out pop {hd[1][0]:.4f} genre {hd[1][1]:.4f}",
        flush=True,
    )

    if embedding:
        Zp = load_ae_embedding(embedding, cat)
        (tp, tg), (hp, hg) = scorer.evaluate_space(Zp), scorer.evaluate_space(
            Zp, held_out=True
        )
        print(
            f"{embedding} latent ({Zp.shape[1]} dims): train pop {tp:.4f} genre {tg:.4f} | "
            f"held-out pop {hp:.4f} genre {hg:.4f}",
            flush=True,
        )
    else:
        Zp = PCA(50, random_state=SEED).fit_transform(Z)
    rows, maps = [], {}
    for p, e in grid:
        Y = tsne(Zp, p, e)
        (tp, tg), (hp, hg) = scorer.evaluate_space(Y), scorer.evaluate_space(
            Y, held_out=True
        )
        k, noise = n_islands(Y)
        name = label(p, e)
        rows.append(
            dict(
                setting=name,
                islands=k,
                no_island=noise,
                train_pop=tp,
                train_genre=tg,
                heldout_pop=hp,
                heldout_genre=hg,
            )
        )
        maps[name] = Y
        np.save(map_file(name), Y)
        print(
            f"{name:22s}: islands {k:3d} ({noise:.0%} in none) | train pop {tp:.4f} genre {tg:.4f} | "
            f"held-out pop {hp:.4f} genre {hg:.4f}",
            flush=True,
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "settings_scores.csv", index=False)
    # choice on train films only: fewest islands among the settings that keep most of the best train pop
    ok = table[table.train_pop >= POP_KEEP * table.train_pop.max()]
    best = (
        setting
        or ok.sort_values(["islands", "train_pop"], ascending=[True, False])
        .iloc[0]
        .setting
    )
    write_choice(maps[best], best, embedding)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--embedding", help="autoencoder run to start from (e.g. AE_W); default: PCA 50"
    )
    ap.add_argument(
        "--exag1-only",
        action="store_true",
        help="only the settings with exaggeration 1",
    )
    ap.add_argument(
        "--setting",
        help='force a setting, e.g. "perp 100, exag 1" (reuses a saved map)',
    )
    args = ap.parse_args()
    main(
        args.embedding,
        [s for s in GRID if s[1] == 1] if args.exag1_only else GRID,
        args.setting,
    )

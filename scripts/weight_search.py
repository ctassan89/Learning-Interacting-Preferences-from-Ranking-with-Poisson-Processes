"""Re-weight the blocks of the feature matrix so that NEIGHBOURING films are liked about as much (R4 project).

Why: the SNCP model assumes that popularity is smooth on the film space (a film inherits the expected
worth eta of its region). On the current map it is not: a film's popularity and that of its neighbours
barely correlate. This script measures that, adds metadata that track how well known a film is, and
searches block weights that make neighbourhoods share both genre and popularity.

METRICS (k nearest neighbours in the weighted feature space, Euclidean)
  pop    popularity smoothness. Users are split in two random halves A and B; n_A, n_B count the lists of
         each half that contain a film. pop = Spearman( log(1 + n_B(film)), mean log(1 + n_A(neighbours)) ),
         averaged with A and B swapped. Using two halves means a film never "predicts itself" through
         the same lists, and the score is the one the model needs: can the neighbours tell how much a
         film is liked?
  genre  mean Jaccard between the genres of a film and of each neighbour (the same test as
         evaluate_embedding.py).
  Both on TRAIN films (neighbours among train films) to choose the weights, and on HELD-OUT films
  (neighbours searched among train films, like a new film) to check the choice.

BLOCKS
  the blocks of data/processed/features.npz (each rescaled back to total variance 1), with the numeric
  block split into year, runtime and budget so that each gets its own weight, plus
    richness  log(1 + number of) keywords, production companies, writers, actors: how well a film is
              documented on TMDb, a proxy of how well known it is (keywords: Spearman 0.27 with n);
    success   only if data/raw/movies_metadata.csv exists: log(1 + vote_count), vote_average,
              log(1 + revenue), log(1 + popularity) from TMDb. These measure success directly (they were
              left out of the shared matrix on purpose, see data/processed/README.md): report it if used.
  No block is built from the users' lists or ratings: the lists are used only to evaluate.

SEARCH
  Coordinate ascent from the current weights: for each block in turn, try every value of GRID and keep
  the best; repeat for ROUNDS rounds. Objective: maximise pop on train films, subject to genre not
  falling below the genre score of the current weights (so neighbours stay of the same kind).

USAGE (repository root)
    python scripts/weight_search.py                 # search, then 2D check of the best weights
    python scripts/weight_search.py --no-2d
OUTPUT  results/weight_search/: search.csv (every weight vector tried), best_weights.json, summary.txt
"""

import argparse
import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parent.parent
PROC = REPO / "data" / "processed"
RAW_META = REPO / "data" / "raw" / "movies_metadata.csv"
OUT = REPO / "results" / "weight_search"

SEED = 2026
K = 10
GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
ROUNDS = 3
GENRE_TOLERANCE = 0.0  # allowed drop of the genre score below the current weights


# ----------------------------------------------------------------------------- data
def load_data():
    cat = pd.read_csv(PROC / "catalogue.csv")
    clean = pd.read_csv(PROC / "movies_clean.csv")
    assert (cat.movieId.values == clean.movieId.values).all()
    z = np.load(PROC / "features.npz")
    X = z["X"].astype(np.float32)
    meta = json.loads((PROC / "blocks.json").read_text())
    lists = pd.read_csv(PROC / "preference_lists_top10.csv")
    return cat, clean, X, meta, lists


def standardise(A):
    A = np.asarray(A, dtype=np.float32)
    A = (A - A.mean(0)) / np.maximum(A.std(0), 1e-8)
    return A / np.sqrt(A.shape[1])  # total variance 1 for the block


def count_names(col):
    return (
        col.fillna("")
        .apply(lambda s: len([t for t in str(s).split("|") if t]))
        .to_numpy()
    )


def build_blocks(X, meta, clean, cat):
    """Dict name -> (n_films, cols) array with total variance 1."""
    blocks = {}
    for name, (a, b) in meta["slices"].items():
        if name == "numeric":
            continue
        B = X[:, a:b] / meta["weights"][name]
        blocks[name] = B / np.sqrt(B.var(0).sum())
    a, b = meta["slices"]["numeric"]
    for j, name in enumerate(["year", "runtime", "budget"]):
        blocks[name] = standardise(X[:, a + j : a + j + 1])
    rich = np.column_stack(
        [
            np.log1p(count_names(clean[c]))
            for c in ["keywords", "companies", "writers", "cast"]
        ]
    )
    blocks["richness"] = standardise(rich)
    if RAW_META.exists():
        m = pd.read_csv(RAW_META, low_memory=False)
        m["id"] = pd.to_numeric(m["id"], errors="coerce")
        m = m.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
        cols = []
        for c in ["vote_count", "vote_average", "revenue", "popularity"]:
            v = (
                pd.to_numeric(m[c], errors="coerce")
                .reindex(cat.tmdbId.values)
                .to_numpy(dtype=float)
            )
            v = np.nan_to_num(v, nan=np.nanmedian(v))
            cols.append(v if c == "vote_average" else np.log1p(np.maximum(v, 0)))
        blocks["success"] = standardise(np.column_stack(cols))
    return blocks


def current_weights(meta, blocks):
    w = {k: float(v) for k, v in meta["weights"].items() if k != "numeric"}
    for name in ["year", "runtime", "budget"]:
        w[name] = float(meta["weights"]["numeric"]) / np.sqrt(
            3
        )  # same distances as the shared matrix
    for name in ["richness", "success"]:
        if name in blocks:
            w[name] = 0.0
    return w


def list_counts(lists, cat, seed=SEED):
    """Counts of lists containing each film, for two random halves of the users."""
    idx = {m: i for i, m in enumerate(cat.movieId)}
    rng = np.random.default_rng(seed)
    half = rng.permutation(len(lists)) % 2
    n = np.zeros((2, len(cat)))
    for h, s in zip(half, lists.top_movies):
        for m in ast.literal_eval(s):
            if m in idx:
                n[h, idx[m]] += 1
    return np.log1p(n)


def genre_sets(clean):
    return [
        frozenset(g for g in str(s).split("|") if g and g != "nan")
        for s in clean.genres
    ]


# ----------------------------------------------------------------------------- metric
class Scorer:
    def __init__(self, blocks, names, cat, logn, genres, k=K):
        self.names = names
        self.blocks = [blocks[b] for b in names]
        self.train = np.flatnonzero(cat.split.values == "train")
        self.held = np.flatnonzero(cat.split.values != "train")
        self.logn, self.k = logn, k
        # genres as a 0/1 matrix: Jaccard = |a & b| / |a | b|
        vocab = sorted(set().union(*genres))
        G = np.zeros((len(genres), len(vocab)), dtype=np.float32)
        for i, s in enumerate(genres):
            for g in s:
                G[i, vocab.index(g)] = 1
        self.G, self.gsize = G, G.sum(1)

    def matrix(self, w):
        return np.concatenate(
            [B * w[n] for B, n in zip(self.blocks, self.names) if w[n] > 0], axis=1
        )

    def neighbours(self, Z, query, base, exclude_self, chunk=2048):
        Zb = Z[base]
        nb = (Zb**2).sum(1)
        out = np.empty((len(query), self.k), dtype=np.int64)
        for s in range(0, len(query), chunk):
            q = Z[query[s : s + chunk]]
            D = nb[None, :] - 2 * q @ Zb.T  # + |q|^2, constant in each row
            if exclude_self:
                D[np.arange(len(q)), np.arange(s, s + len(q))] = np.inf
            part = np.argpartition(D, self.k, axis=1)[:, : self.k]
            out[s : s + chunk] = base[part]
        return out

    def scores(self, nbr, films):
        pop = np.mean(
            [
                spearmanr(self.logn[b][films], self.logn[a][nbr].mean(1)).correlation
                for a, b in [(0, 1), (1, 0)]
            ]
        )
        inter = np.einsum("ig,ikg->ik", self.G[films], self.G[nbr])
        union = self.gsize[films][:, None] + self.gsize[nbr] - inter
        genre = float(np.mean(np.where(union > 0, inter / np.maximum(union, 1), 0)))
        return float(pop), genre

    def evaluate(self, w, held_out=False):
        if all(w[n] == 0 for n in self.names):
            return -1.0, 0.0
        Z = self.matrix(w)
        if held_out:
            return self.scores(
                self.neighbours(Z, self.held, self.train, False), self.held
            )
        return self.scores(self.neighbours(Z, self.train, self.train, True), self.train)

    def evaluate_space(self, Z, held_out=False):
        """Same scores on given coordinates (e.g. a 2D map)."""
        Z = np.asarray(Z, dtype=np.float32)
        if held_out:
            return self.scores(
                self.neighbours(Z, self.held, self.train, False), self.held
            )
        return self.scores(self.neighbours(Z, self.train, self.train, True), self.train)


# ----------------------------------------------------------------------------- search
def search(scorer, w0, genre_floor, log):
    rows = []

    def objective(pop, genre):
        return pop if genre >= genre_floor else pop - 10 * (genre_floor - genre)

    best = dict(w0)
    pop, genre = scorer.evaluate(best)
    best_obj = objective(pop, genre)
    rows.append(dict(best, pop=pop, genre=genre, round=0))
    log(f"start: pop {pop:.4f}, genre {genre:.4f}")
    for r in range(1, ROUNDS + 1):
        improved = False
        for name in scorer.names:
            for v in GRID:
                if v == best[name]:
                    continue
                w = dict(best, **{name: v})
                p, g = scorer.evaluate(w)
                rows.append(dict(w, pop=p, genre=g, round=r))
                if objective(p, g) > best_obj + 1e-4:
                    best, best_obj, pop, genre, improved = (
                        w,
                        objective(p, g),
                        p,
                        g,
                        True,
                    )
            log(
                f"round {r} {name:10s} -> {best[name]:<4}  pop {pop:.4f}  genre {genre:.4f}"
            )
        if not improved:
            break
    return best, pd.DataFrame(rows)


def map_2d(Z, method, seed=SEED):
    if method == "umap":
        import umap

        return umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=seed).fit_transform(
            Z
        )
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    Zp = PCA(50, random_state=seed).fit_transform(Z)
    return TSNE(2, perplexity=30, init="pca", random_state=seed).fit_transform(Zp)


def main(do_2d=True):
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    cat, clean, X, meta, lists = load_data()
    blocks = build_blocks(X, meta, clean, cat)
    names = list(blocks)
    scorer = Scorer(blocks, names, cat, list_counts(lists, cat), genre_sets(clean))
    w0 = current_weights(meta, blocks)
    log(f"blocks: {names}")
    log(
        "success block (TMDb votes, revenue): "
        + ("used" if "success" in blocks else "not available (no data/raw)")
    )

    pop0, genre0 = scorer.evaluate(w0)
    best, table = search(scorer, w0, genre0 - GENRE_TOLERANCE, log)
    table.to_csv(OUT / "search.csv", index=False)
    (OUT / "best_weights.json").write_text(json.dumps(best, indent=2))

    log("\n                     train pop  train genre  held-out pop  held-out genre")
    for label, w in [("current weights", w0), ("best weights", best)]:
        tr, he = scorer.evaluate(w), scorer.evaluate(w, held_out=True)
        log(f"{label:20s} {tr[0]:9.4f} {tr[1]:12.4f} {he[0]:13.4f} {he[1]:15.4f}")
    if (
        do_2d
    ):  # does a 2D map keep the neighbourhoods? (the 2D map is fitted on all films, as in the project)
        for label, w in [("current", w0), ("best", best)]:
            Z = scorer.matrix(w)
            for method in ["umap", "tsne"]:
                Y = map_2d(Z, method)
                np.savez_compressed(
                    OUT / f"{label}_{method}_2d.npz", Z=Y, movieId=cat.movieId.values
                )
                tr, he = scorer.evaluate_space(Y), scorer.evaluate_space(
                    Y, held_out=True
                )
                log(
                    f"{label + ' -> ' + method + ' 2D':20s} {tr[0]:9.4f} {tr[1]:12.4f} {he[0]:13.4f} {he[1]:15.4f}"
                )
    log("\nbest weights: " + ", ".join(f"{k} {v}" for k, v in best.items()))
    log(f"time {time.time() - t0:.0f} s")
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-2d", action="store_true")
    main(do_2d=not ap.parse_args().no_2d)

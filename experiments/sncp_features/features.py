"""Step 1. The informative feature space (26 features) and its weights.

Features of film j (catalogue of 9025 films, data/processed/movies_clean.csv), all from TMDb metadata,
never from the users' lists:
  continuous (6)  year, log runtime, cast frequency, director frequency, companies frequency, keyword count
                  frequency of a name = number of catalogue films where it appears; a film gets the mean over
                  its top-5 cast / its directors / its companies, then log(1 + .); keyword count = log(1 + #).
                  Each is standardised (mean 0, sd 1). Budget is left out (missing for half of the films).
  genres (20)     0/1 indicators of the TMDb genres.

Weights: x_jk -> sqrt(lambda_k) x_jk, so that the Euclidean distance is d^2 = sum_k lambda_k (x_ik - x_jk)^2.
One lambda per continuous feature and one shared lambda_g for the 20 genres (with 0/1 genres the genre part of
d^2 is lambda_g times the number of genres in which two films differ). Chosen by coordinate ascent on the
neighbour metric of scripts/weight_search.py (pop: popularity of a film vs its 10 neighbours, genre: Jaccard),
on the train films, with list counts from the TRAINING users of the held-out test only (same split as
experiments/sncp/predictive.py), so that the held-out users never inform the space.

    python -m experiments.sncp_features.features
Writes results/sncp_features/features.npz, weights.json, weight_search.csv, summary.txt
"""

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.weight_search import Scorer, genre_sets

CLEAN = Path("data/processed/movies_clean.csv")
LISTS = Path("data/processed/preference_lists_top10.csv")
OUT = Path("results/sncp_features")
CONT = [
    "year",
    "runtime",
    "cast_freq",
    "director_freq",
    "companies_freq",
    "keyword_count",
]
GRID = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
ROUNDS = 3
TEST_FRACTION, SEED = 0.2, 2026  # = experiments/sncp/predictive.py


def names(col):
    return [[n for n in str(s).split("|") if n and n != "nan"] for s in col]


def mean_frequency(col, top=None):
    lists = [l[:top] if top else l for l in names(col)]
    freq = pd.Series([n for l in lists for n in l]).value_counts()
    return np.log1p(np.array([freq[l].mean() if l else 0.0 for l in lists]))


def build(clean):
    raw = pd.DataFrame(
        {
            "year": clean.year.astype(float),
            "runtime": np.log(
                clean.runtime.fillna(clean.runtime.median()).clip(lower=1)
            ),
            "cast_freq": mean_frequency(clean.cast, top=5),
            "director_freq": mean_frequency(clean.directors),
            "companies_freq": mean_frequency(clean.companies),
            "keyword_count": np.log1p([len(l) for l in names(clean.keywords)]),
        }
    )
    X = ((raw - raw.mean()) / raw.std()).to_numpy(np.float32)
    vocab = sorted({g for l in names(clean.genres) for g in l})
    G = np.zeros((len(clean), len(vocab)), np.float32)
    for i, l in enumerate(names(clean.genres)):
        G[i, [vocab.index(g) for g in l]] = 1
    return raw, X, G, vocab


def training_counts(clean):
    """log(1 + count) of each film in two random halves of the TRAINING users of the held-out test."""
    raw = [ast.literal_eval(r) for r in pd.read_csv(LISTS).top_movies]
    rng = np.random.default_rng(SEED)
    is_test = np.zeros(len(raw), bool)
    is_test[
        rng.choice(len(raw), int(round(TEST_FRACTION * len(raw))), replace=False)
    ] = True
    idx = {m: i for i, m in enumerate(clean.movieId)}
    half = np.random.default_rng(SEED).permutation(len(raw)) % 2
    n = np.zeros((2, len(clean)))
    for u, r in enumerate(raw):
        if not is_test[u]:
            for m in r:
                if m in idx:
                    n[half[u], idx[m]] += 1
    return np.log1p(n)


def weighted(X, G, lam):
    """The weighted space of alternative A: sqrt(lambda) times each feature."""
    s = np.sqrt([lam[c] for c in CONT]).astype(np.float32)
    return np.concatenate([X * s, G * np.float32(np.sqrt(lam["genres"]))], axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    clean = pd.read_csv(CLEAN)
    raw, X, G, vocab = build(clean)
    blocks = {c: X[:, [k]] for k, c in enumerate(CONT)} | {"genres": G}
    scorer = Scorer(
        blocks, CONT + ["genres"], clean, training_counts(clean), genre_sets(clean)
    )
    lines = []

    def log(s):
        print(s, flush=True)
        lines.append(s)

    log(
        "Spearman of each feature with log(1 + count in the training users' lists), all films:"
    )
    n_all = np.expm1(scorer.logn).sum(0)
    for c in CONT:
        log(
            f"  {c:15s} {pd.Series(raw[c]).corr(pd.Series(np.log1p(n_all)), method='spearman'):+.3f}"
        )

    def obj(p, g, floor):
        return p if g >= floor else p - 10 * (floor - g)

    best = {c: 1.0 for c in CONT} | {"genres": 1.0}
    pop, genre = scorer.evaluate(best)
    floor = genre
    log(f"equal weights: pop {pop:.4f}, genre {genre:.4f} (genre floor)")
    rows = [dict(best, pop=pop, genre=genre, round=0)]
    for r in range(1, ROUNDS + 1):
        improved = False
        for name in scorer.names:
            for v in GRID:
                if v == best[name]:
                    continue
                w = dict(best, **{name: v})
                p, g = scorer.evaluate(w)
                rows.append(dict(w, pop=p, genre=g, round=r))
                if obj(p, g, floor) > obj(pop, genre, floor) + 1e-4:
                    best, pop, genre, improved = w, p, g, True
            log(
                f"round {r} {name:15s} -> {best[name]:<4}  pop {pop:.4f}  genre {genre:.4f}"
            )
        if not improved:
            break
    ho = scorer.evaluate(best, held_out=True)
    ho0 = scorer.evaluate({c: 1.0 for c in CONT} | {"genres": 1.0}, held_out=True)
    log(
        f"held-out films: equal weights pop {ho0[0]:.4f} genre {ho0[1]:.4f}; chosen pop {ho[0]:.4f} genre {ho[1]:.4f}"
    )
    log("chosen weights: " + json.dumps(best))

    pd.DataFrame(rows).to_csv(OUT / "weight_search.csv", index=False)
    (OUT / "weights.json").write_text(json.dumps(best, indent=2))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    np.savez_compressed(
        OUT / "features.npz",
        movieId=clean.movieId.to_numpy(),
        X=X,
        G=G,
        cont=np.array(CONT),
        genres=np.array(vocab),
        split=clean.split.to_numpy(),
        logn=scorer.logn,
    )


if __name__ == "__main__":
    main()

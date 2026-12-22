"""How good are the predictions? Held-out users test for the SNCP model on one or more maps vs the base model.

The users are split at random: the models are fitted on 80% of the lists and judged on the other 20%,
which they never see.

    python -m experiments.sncp.predictive                     # the re-weighted openTSNE map + base model
    python -m experiments.sncp.predictive --maps new old      # also the UMAP map with the old weights
    python -m experiments.sncp.predictive --maps new old --shuffles 5   # + 5 maps with shuffled positions
    python -m experiments.sncp.visual_check                   # one figure from the outputs

Scores on the held-out lists (all from the posterior draws of the normalised weights p):
  log score     mean over held-out lists of log p(list | training lists), the Plackett–Luce probability
                of the whole top-10 averaged over the posterior (higher = better).
  log per pick  mean log probability of each pick, for picks of films seen in training and of new films.
  new films     films in NO training list (the base model gives them all the same weight): do the ones that
                appear in held-out lists get a larger predicted weight? AUC (0.5 = no better than chance).
  ranking       Spearman between the predicted weight and the number of held-out lists containing a film,
                over all films and over the films in no training list.
Maps
  new   results/dimensionality_reduction/weighted_tsne/film_space_2d.csv (scripts/make_film_space_2d.py)
  old   results/weight_search/current_umap_2d.npz: UMAP 2D of the shared matrix with the old block weights,
        the kind of map of the first SNCP run (AE_A + UMAP is not in this checkout)
Output  results/sncp/predictive/scores.csv (printed too) and predictions.npz (posterior mean weight of
        every film under every model, in the order of the new map, with the training / held-out counts).
"""

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from experiments.sncp.real_data import LISTS, L_REAL, real_hyper
from experiments.sncp.sampler import Data, Hyper, run_chain

MAPS = {
    "new": Path("results/dimensionality_reduction/weighted_tsne/film_space_2d.csv"),
    "old": Path("results/weight_search/current_umap_2d.npz"),
}
OUT = Path("results/sncp/predictive")
TEST_FRACTION = 0.2
SEED = 2026
# total mass of the base model: 10 as in real_data.fit, and 300 = the prior total mass of the SNCP (a0 / b0),
# the fair comparison
BASE_ALPHAS = (10.0, 300.0)


def positions(path):
    """movieId and standardised coordinates (one common sd, as in real_data.load)."""
    if path.suffix == ".npz":
        z = np.load(path)
        pos = pd.DataFrame(
            {"movieId": z["movieId"], "x": z["Z"][:, 0], "y": z["Z"][:, 1]}
        )
    else:
        pos = pd.read_csv(path)
    xy = pos[["x", "y"]].to_numpy(float)
    xy = xy - xy.mean(0)
    return pos.movieId.to_numpy(), xy / np.sqrt((xy**2).sum(1).mean() / 2)


def lists_matrix(raw, index):
    m = max(len(r) for r in raw)
    out = np.full((len(raw), m), -1)
    for u, r in enumerate(raw):
        kept = [index[mid] for mid in r if mid in index]
        out[u, : len(kept)] = kept
    return out


def _chain(job):
    seed, lists, x, iters, burn, thin, alpha = job
    data = Data(lists, x)
    if alpha:  # base model of Caron, Teh & Murphy: w_j ~ Gamma(alpha / J, 1)
        return run_chain(
            data,
            1,
            Hyper(),
            iters,
            burn,
            seed,
            fixed_eta=np.full(data.J, alpha / data.J),
            thin=thin,
            dtype=np.float32,
        )["p"]
    return run_chain(
        data, L_REAL, real_hyper(), iters, burn, seed, thin=thin, dtype=np.float32
    )["p"]


def draws(lists, x, args, pool, alpha=None):
    """Posterior draws of p; alpha given = base model with total mass alpha, else the SNCP."""
    n = 2 if alpha else args.chains
    seeds = np.random.SeedSequence(99 if alpha else 1234).spawn(n)
    iters, burn = (
        (args.iters_base, args.burn_base) if alpha else (args.iters, args.burn)
    )
    res = pool.map(
        _chain, [(s, lists, x, iters, burn, args.thin, alpha) for s in seeds]
    )
    return np.concatenate(res).astype(np.float64)  # (draws, J)


def log_score(P, test):
    """log mean_s PL(list | p_s) for each held-out list; P (S, J) normalised weights."""
    logP = np.log(np.maximum(P, 1e-300))
    out = []
    for r in test:
        r = r[r >= 0]
        chosen = P[:, r]
        before = np.concatenate(
            [np.zeros((len(P), 1)), np.cumsum(chosen[:, :-1], axis=1)], axis=1
        )
        ll = (logP[:, r] - np.log(np.maximum(1 - before, 1e-300))).sum(1)
        out.append(logsumexp(ll) - np.log(len(P)))
    return np.array(out)


def step_scores(P, test, seen):
    """Mean log probability of each pick (posterior mean probability), split by whether the picked film is
    in some training list: shows where a model wins or loses."""
    p = P.mean(0)
    logs, flags = [], []
    for r in test:
        r = r[r >= 0]
        before = np.concatenate([[0.0], np.cumsum(p[r][:-1])])
        logs.append(
            np.log(np.maximum(p[r], 1e-300)) - np.log(np.maximum(1 - before, 1e-300))
        )
        flags.append(seen[r])
    logs, flags = np.concatenate(logs), np.concatenate(flags)
    return logs[flags].mean(), logs[~flags].mean()


def scores(P, test, n_train, n_test):
    ls = log_score(P, test)
    p = P.mean(0)
    unseen = n_train == 0
    auc = (
        roc_auc_score(n_test[unseen] > 0, p[unseen])
        if (n_test[unseen] > 0).any()
        else np.nan
    )
    seen_pick, new_pick = step_scores(P, test, ~unseen)
    return dict(
        log_score=ls.mean(),
        log_per_pick_seen=seen_pick,
        log_per_pick_new=new_pick,
        new_film_auc=auc,
        spearman_all=spearmanr(p, n_test).correlation,
        spearman_new=spearmanr(p[unseen], n_test[unseen]).correlation,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", nargs="+", default=["new"], choices=list(MAPS))
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--burn", type=int, default=2000)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument("--chains", type=int, default=4)
    ap.add_argument("--iters-base", type=int, default=3000)
    ap.add_argument("--burn-base", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument(
        "--shuffles",
        type=int,
        default=0,
        help="also fit the SNCP on this many maps with the film positions of the new map shuffled "
        "at random (null test: a map that carries no information)",
    )
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    raw = [eval(r) for r in pd.read_csv(LISTS).top_movies]  # lists of movieIds
    rng = np.random.default_rng(SEED)
    is_test = np.zeros(len(raw), bool)
    is_test[
        rng.choice(len(raw), int(round(TEST_FRACTION * len(raw))), replace=False)
    ] = True

    ref_ids, ref_x = positions(
        MAPS["new"]
    )  # every prediction is stored in the order of the new map
    runs = [(f"SNCP, {name} map", *positions(MAPS[name])) for name in args.maps]
    for k in range(args.shuffles):
        perm = np.random.default_rng(1000 + k).permutation(len(ref_ids))
        runs.append((f"SNCP, shuffled map {k + 1}", ref_ids, ref_x[perm]))

    def counts(ids):
        L = lists_matrix(raw, {m: i for i, m in enumerate(ids)})
        train, test = L[~is_test], L[is_test]
        return (
            train,
            test,
            np.bincount(train[train >= 0], minlength=len(ids)),
            np.bincount(test[test >= 0], minlength=len(ids)),
        )

    rows, preds = [], {}
    with mp.get_context().Pool(args.workers) as pool:
        train, test, n_train, n_test = counts(ref_ids)
        print(
            f"{(~is_test).sum()} training lists, {is_test.sum()} held-out lists; {(n_test > 0).sum()} films in "
            f"held-out lists, {((n_test > 0) & (n_train == 0)).sum()} of them in no training list",
            flush=True,
        )
        for alpha in BASE_ALPHAS:
            P = draws(train, ref_x, args, pool, alpha)
            label = f"base model, alpha {alpha:g}"
            rows.append(dict(model=label, **scores(P, test, n_train, n_test)))
            preds[label] = P.mean(0)
        print("base models done", flush=True)
        for label, ids, x in runs:
            t0 = time.time()
            train, test, n_tr, n_te = counts(ids)
            P = draws(train, x, args, pool)
            rows.append(dict(model=label, **scores(P, test, n_tr, n_te)))
            order = pd.Series(np.arange(len(ids)), index=ids).loc[ref_ids].to_numpy()
            preds[label] = P.mean(0)[order]
            print(f"{label} done in {time.time() - t0:.0f} s", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "scores.csv", index=False)
    np.savez_compressed(
        OUT / "predictions.npz",
        movieId=ref_ids,
        n_train=n_train,
        n_test=n_test,
        is_test=is_test,
        models=np.array(list(preds)),
        p_mean=np.stack(list(preds.values())),
    )
    pd.set_option("display.width", 160)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

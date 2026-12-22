"""Alternative B with the fast sampler: long chains on the real space (convergence + prediction) and the null test
on shuffled spaces, on the same held-out users as run_all.py.

    python -m experiments.sncp_features.predict_b
Writes results/sncp_features/B_full_6_long.npz (thinned eta and mothers, posterior mean of p) and _long.json
"""

import argparse
import json
import multiprocessing as mp
import time

import numpy as np

from experiments.sncp.predictive import lists_matrix, scores
from experiments.sncp_features.check import load_space
from experiments.sncp_features.converge import _job, report
from experiments.sncp_features.features import OUT
from experiments.sncp_features.run_all import RUNS, split
from experiments.sncp_features.sampler import split_rhat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="B_full_6")
    ap.add_argument("--L", type=int, default=20)
    ap.add_argument("--iters", type=int, default=250000)
    ap.add_argument("--burn", type=int, default=30000)
    ap.add_argument("--iters-null", type=int, default=30000)
    ap.add_argument("--shuffles", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    ids, x, G = load_space(a.space)
    raw, is_test = split()
    lists = lists_matrix(raw, {m: i for i, m in enumerate(ids)})
    train, test = lists[~is_test], lists[is_test]
    n_train, n_test = (
        np.bincount(t[t >= 0], minlength=len(ids)) for t in (train, test)
    )
    jobs = [(train, x, G, a.L, a.iters, a.burn, 200, 900 + k, 1.0) for k in range(4)]
    for k in range(a.shuffles):
        q = np.random.default_rng(1000 + k).permutation(len(ids))
        jobs += [
            (train, x[q], G[q], a.L, a.iters_null, 10000, 50, 2000 + 10 * k + c, 1.0)
            for c in range(2)
        ]
    t0 = time.time()
    with mp.Pool(a.workers) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    real = res[:4]
    H = np.stack([r["eta_norm"] for r in real]).astype(float)
    P = np.concatenate([r["p"] for r in real]).astype(float)
    out = dict(
        real=scores(P, test, n_train, n_test),
        base=json.loads((RUNS / "base_alpha300.json").read_text()),
    )
    out["shuffled"] = [
        scores(
            np.concatenate([r["p"] for r in res[4 + 2 * k : 6 + 2 * k]]).astype(float),
            test,
            n_train,
            n_test,
        )
        for k in range(a.shuffles)
    ]
    out["per_chain"] = [
        scores(r["p"].astype(float), test, n_train, n_test) for r in real
    ]
    r = split_rhat(H)
    out["rhat_eta"] = {str(q): float(np.quantile(r, q)) for q in (0.5, 0.9, 0.99, 1.0)}
    out["share_below_1.01"] = float((r < 1.01).mean())
    out["seconds"] = time.time() - t0
    np.savez_compressed(
        OUT / f"{a.space}_long.npz",
        eta=H.astype(np.float32),
        rhat=r,
        p_mean=P.mean(0),
        movieId=ids,
        **{
            k: np.stack([c[k] for c in real]).astype(np.float32)
            for k in ("gamma", "tau", "sigma2", "theta")
        },
    )
    (OUT / f"{a.space}_long.json").write_text(json.dumps(out, indent=1, default=float))
    print(report(H), "| share of films below 1.01:", round(out["share_below_1.01"], 3))
    for name, s in (
        [("base", out["base"]), ("real", out["real"])]
        + [(f"shuffled {k}", s) for k, s in enumerate(out["shuffled"])]
        + [(f"real, chain {k}", s) for k, s in enumerate(out["per_chain"])]
    ):
        print(
            f"{name:14s} log score {s['log_score']:.3f}  AUC new {s['new_film_auc']:.3f}"
        )
    print(f"{out['seconds']:.0f} s")


if __name__ == "__main__":
    main()

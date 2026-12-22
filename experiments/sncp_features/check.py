"""Step 3. Does the new sampler recover a known truth? Simulated lists in real feature spaces.

For each space: a true set of 5 mothers (tau at random films, sigma2 and gamma fixed, for B a genre profile
taken from the films around tau), eta at the films, w ~ Gamma(eta, 1), then 671 top-10 lists (as many as the
real data). The sampler (L = 20, 4 chains) is run on the simulated lists; we check
  corr     Spearman correlation of posterior mean and true normalised eta (and p) over the films
  cover    share of films whose true p (and normalised eta) is inside the 90% posterior interval (~0.90)
  R-hat    median and max split R-hat of normalised eta and p over the films

    python -m experiments.sncp_features.check --spaces B_full_6 A_full_26 A_umap_5
Writes results/sncp_features/check.csv
"""

import argparse
import multiprocessing as mp

import numpy as np
from scipy.stats import spearmanr
import pandas as pd

from experiments.sncp_features.reduce import SPACES
from experiments.sncp_features.features import OUT
from experiments.sncp_features.sampler import (
    FData,
    State,
    Mothers,
    default_hyper,
    run_chain,
    split_rhat,
)
from experiments.sncp.sampler import sample_log_gamma

L_FIT, L_TRUE, N, M = 20, 5, 671, 10


def load_space(tag):
    z = np.load(SPACES / f"{tag}.npz")
    x = z["x"] - z["x"].mean(0)
    x = x / np.sqrt(
        (x**2).sum(1).mean() / x.shape[1]
    )  # one common sd: the weights are kept
    return z["movieId"], x, (z["G"] if "G" in z else None)


def _chain(job):
    seed, lists, x, G, iters, burn, base = job
    data = FData(lists, x, G)
    h = default_hyper(x)
    if base is not None:
        return run_chain(
            data, 1, h, iters, burn, seed, fixed_eta=np.full(data.J, base / data.J)
        )
    return run_chain(data, L_FIT, h, iters, burn, seed)


def simulate(x, G, rng):
    h = default_hyper(x)
    J = len(x)
    centres = rng.choice(J, L_TRUE, replace=False)
    logit = None
    if G is not None:
        near = [np.argsort(((x - x[c]) ** 2).sum(1))[:300] for c in centres]
        pi = np.stack([(G[nb].mean(0) * 0.9 + 0.02) for nb in near])
        logit = np.log(pi) - np.log1p(-pi)
    M = Mothers(
        np.array([120.0, 80.0, 50.0, 30.0, 20.0]),
        x[centres].copy(),
        np.full(L_TRUE, h.b_sigma / (h.a_sigma - 1)),
        logit,
    )
    data0 = FData(np.zeros((1, 1), int), x, G)
    eta = State(M, data0).eta
    logw = sample_log_gamma(eta, np.ones(J), rng)
    lists = np.argsort(-(logw[None] + rng.gumbel(size=(N, J))), axis=1)[:, :M_]
    p = np.exp(logw - logw.max())
    return lists, eta / eta.sum(), p / p.sum()


M_ = M


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--spaces", nargs="+", default=["B_full_6", "A_full_26", "A_umap_5"]
    )
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--burn", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()
    rows = []
    with mp.get_context().Pool(args.workers) as pool:
        for tag in args.spaces:
            _, x, G = load_space(tag)
            lists, eta_true, p_true = simulate(x, G, np.random.default_rng(7))
            seeds = np.random.SeedSequence(11).spawn(4)
            res = pool.map(
                _chain, [(s, lists, x, G, args.iters, args.burn, None) for s in seeds]
            )
            P = np.stack([r["p"] for r in res]).astype(float)
            H = np.stack([r["eta_norm"] for r in res]).astype(float)
            row = dict(space=tag)
            for name, D, truth in [("p", P, p_true), ("eta", H, eta_true)]:
                flat = D.reshape(-1, D.shape[-1])
                lo, hi = np.quantile(flat, [0.05, 0.95], axis=0)
                rh = split_rhat(D)
                row |= {
                    f"corr_{name}": spearmanr(flat.mean(0), truth).correlation,
                    f"cover_{name}": np.mean((truth >= lo) & (truth <= hi)),
                    f"rhat_{name}_median": np.median(rh),
                    f"rhat_{name}_max": rh.max(),
                }
            acc = np.stack([r["accept"] for r in res]).mean((0, 1))
            row["accept"] = " ".join(f"{a:.2f}" for a in acc)
            g = np.stack([r["gamma"] for r in res]).mean((0, 1))
            row["active_mothers"] = int((g > 0.01 * g.sum()).sum())
            rows.append(row)
            print(pd.Series(row).to_string(), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "check.csv", index=False)


if __name__ == "__main__":
    main()

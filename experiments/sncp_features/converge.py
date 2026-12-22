"""Does alternative B converge? Several chains of sampler_b on the training users, diagnostics of normalised eta.

    python -m experiments.sncp_features.converge --L 10 20 --iters 3000 --burn 1000 --chains 7
Writes results/sncp_features/converge/<space>_L<L>_<iters>.npz (thinned draws of eta and the mothers)
"""

import argparse
import multiprocessing as mp
import time

import numpy as np

from experiments.sncp.predictive import lists_matrix
from experiments.sncp_features.check import load_space
from experiments.sncp_features.features import OUT
from experiments.sncp_features.run_all import split
from experiments.sncp_features.sampler import default_hyper, split_rhat
from experiments.sncp_features.sampler_b import run_chain_b

DIR = OUT / "converge"


def _job(a):
    lists, x, G, L, iters, burn, thin, seed, s2 = a
    h = default_hyper(x)
    h.b_sigma *= s2
    return run_chain_b(lists, x, G, L, h, iters, burn, seed, thin=thin)


def report(H):
    """H (chains, draws, films): split R-hat of eta and of log eta, and how much the chains agree."""
    r, rl = split_rhat(H), split_rhat(np.log(np.maximum(H, 1e-30)))
    c = np.corrcoef(np.log(np.maximum(H.mean(1), 1e-30)))
    return (
        f"R-hat eta median {np.median(r):.3f} 99% {np.quantile(r, .99):.3f} max {r.max():.3f} | log eta median "
        f"{np.median(rl):.3f} 99% {np.quantile(rl, .99):.3f} | corr. of log eta between chains min "
        f"{c.min():.3f} mean {c[np.triu_indices(len(c), 1)].mean():.3f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default="B_full_6")
    ap.add_argument("--L", type=int, nargs="+", default=[10, 20])
    ap.add_argument("--iters", type=int, default=3000)
    ap.add_argument("--burn", type=int, default=1000)
    ap.add_argument("--chains", type=int, default=7)
    ap.add_argument("--thin", type=int, default=10)
    ap.add_argument(
        "--sigma2-scale",
        type=float,
        default=1.0,
        help="multiplies the prior mean of sigma2",
    )
    a = ap.parse_args()
    DIR.mkdir(parents=True, exist_ok=True)
    ids, x, G = load_space(a.space)
    raw, is_test = split()
    lists = lists_matrix(raw, {m: i for i, m in enumerate(ids)})[~is_test]
    jobs = [
        (lists, x, G, L, a.iters, a.burn, a.thin, 500 + k, a.sigma2_scale)
        for L in a.L
        for k in range(a.chains)
    ]
    t0 = time.time()
    with mp.Pool(min(len(jobs), mp.cpu_count() - 2)) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    print(f"{time.time() - t0:.0f} s")
    for i, L in enumerate(a.L):
        rs = res[i * a.chains : (i + 1) * a.chains]
        H = np.stack([r["eta_norm"] for r in rs]).astype(float)
        print(f"L = {L}: {report(H)}")
        print(
            "   accept (gamma tau tau1 s2 genres jump transfer)",
            np.mean([r["accept"] for r in rs], 0).round(3),
        )
        for r in rs:
            g = r["gamma"].mean(0)
            o = np.argsort(-g)[:6]
            print(
                "   chain: total mass %.0f, biggest mothers %s sigma2 %s"
                % (g.sum(), (g[o] / g.sum()).round(2), r["sigma2"].mean(0)[o].round(2))
            )
        tag = f"{a.space}_L{L}_{a.iters}" + (
            "" if a.sigma2_scale == 1 else f"_s{a.sigma2_scale:g}"
        )
        np.savez_compressed(
            DIR / f"{tag}.npz",
            eta=H.astype(np.float32),
            **{
                k: np.stack([r[k] for r in rs]).astype(np.float32)
                for k in ("gamma", "tau", "sigma2", "theta")
            },
        )


if __name__ == "__main__":
    main()

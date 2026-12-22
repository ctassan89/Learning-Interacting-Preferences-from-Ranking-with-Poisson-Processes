"""Is sampler_b.py correct? (about a minute)
  prior  with a flat likelihood the moves must return the prior (tests every Hastings ratio)
  ll     the fast log-likelihood equals the log-Gamma formula of sampler.py, up to a constant
  old    on a small problem (300 films, 100 lists, 3 mothers) it gives the posterior of sampler.py

    python -m experiments.sncp_features.check_b
"""

import multiprocessing as mp

import numpy as np
from scipy import stats

from experiments.sncp_features.check import load_space
from experiments.sncp_features.sampler import (
    collapsed,
    default_hyper,
    run_chain,
    FData,
    sample_log_gamma,
)
from experiments.sncp_features.sampler_b import _ll, run_chain_b


def problem():
    _, x, G = load_space("B_full_6")
    rng = np.random.default_rng(3)
    sub = rng.choice(len(x), 300, replace=False)
    x, G = x[sub], G[sub]
    h = default_hyper(x, k_nn=20)
    c = x[0]
    eta = np.exp(-((x - c) ** 2).sum(1) / 4)
    eta = 60 * eta / eta.sum()
    lw = sample_log_gamma(eta, np.ones(300), rng)
    lists = np.argsort(-(lw + rng.gumbel(size=(100, 300))), axis=1)[:, :10]
    return lists, x, G, h


def job(a):
    kind, seed = a
    lists, x, G, h = problem()
    if kind == "old":
        return run_chain(FData(lists, x, G), 3, h, 16000, 2000, seed, thin=10)
    return run_chain_b(
        lists,
        x,
        G,
        3,
        h,
        60000 if kind == "prior" else 30000,
        3000,
        seed,
        thin=10,
        prior_only=kind == "prior",
    )


def main():
    lists, x, G, h = problem()
    rng = np.random.default_rng(0)
    n = np.bincount(lists.ravel(), minlength=300)
    o = np.argsort(n == 0, kind="stable")
    J1 = (n > 0).sum()
    d = []
    E = np.where(n > 0, rng.random(300) * 5, 7.0)
    for _ in range(5):
        eta = rng.gamma(0.3, size=300) + 1e-6
        fast = _ll(
            eta[o][:J1], eta.sum(), n[o][:J1], np.log1p(E[o][:J1]), np.log1p(7.0)
        )
        d.append(fast - collapsed(FData(lists, x, G), E)(eta))
    print("ll: spread of the difference (must be 0):", np.ptp(d))

    kinds = ["prior"] * 4 + ["new"] * 5 + ["old"] * 5
    with mp.Pool(min(14, mp.cpu_count() - 1)) as pool:
        res = pool.map(job, [(k, 100 + i) for i, k in enumerate(kinds)], chunksize=1)
    pr = [r for k, r in zip(kinds, res) if k == "prior"]
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    print("prior: P(draw < prior quantile), must be", q, "(+- sd over chains)")
    laws = dict(
        gamma=stats.gamma(h.a0 / 3, scale=1 / h.b0),
        sigma2=stats.invgamma(h.a_sigma, scale=h.b_sigma),
        tau=stats.norm(),
        pi=stats.beta(h.a_pi, h.b_pi),
    )
    for name, law in laws.items():
        f = np.array(
            [
                [(v < law.ppf(p)).mean() for p in q]
                for v in [
                    (
                        r["tau"] / h.s
                        if name == "tau"
                        else 1 / (1 + np.exp(-r["theta"])) if name == "pi" else r[name]
                    )
                    for r in pr
                ]
            ]
        )
        print(f"  {name:7s}", f.mean(0).round(3), "+-", f.std(0).round(3))
    new, old = ([r for k, r in zip(kinds, res) if k == kk] for kk in ("new", "old"))
    for key in ("eta_norm", "p"):
        a, b = (
            np.stack([r[key].mean(0) for r in rs]).astype(float) for rs in (new, old)
        )
        se = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / 5)
        z = (a.mean(0) - b.mean(0)) / se
        print(
            f"old vs new, {key}: corr {np.corrcoef(a.mean(0), b.mean(0))[0, 1]:.4f}, "
            f"share |t| > 2.3 (about 0.05 expected) {np.mean(abs(z) > 2.3):.3f}"
        )
    for nm, rs in (("new", new), ("old", old)):
        t = [np.log(r["gamma"].sum(1)).mean() for r in rs]
        print(
            f"  {nm}: mean log total mass {np.mean(t):.3f} +- {np.std(t) / np.sqrt(4):.3f}"
        )


if __name__ == "__main__":
    main()

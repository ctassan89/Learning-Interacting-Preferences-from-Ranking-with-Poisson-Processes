"""First run of the truncated shot-noise Plackett–Luce model on the real top-10 lists (step 5).

    python -m experiments.sncp.real_data --step prior    # prior predictive check to calibrate the scale of eta
    python -m experiments.sncp.real_data --step fit      # 4 chains in parallel + the base model, then summaries
    python -m experiments.sncp.real_data --step summary  # summaries and figures again from posterior.npz

Data:
  lists      data/processed/preference_lists_top10.csv (671 users)
  positions  results/dimensionality_reduction/AE_A/film_space_2d.csv (AE_A + UMAP 2D, the map of the
             presentation; written by experiments/dimensionality_reduction/plot_film_space.py)
The 15 ranked films without metadata have no position: they are removed from the catalogue and from the
lists (32 lists become top-9 or top-8, still Plackett–Luce lists by Luce's axiom). Coordinates are
standardised (centred, divided by one common standard deviation, so the kernels stay circular).

Writes in results/sncp/real/ (or --out): prior_predictive.png, posterior.npz, films.csv, eta_map.png,
never_ranked.png, diagnostics.png. Another map: --positions <film_space_2d.csv> --out <folder>, e.g. the
re-weighted openTSNE map of scripts/make_film_space_2d.py:
    python -m experiments.sncp.real_data --step fit \
        --positions results/dimensionality_reduction/weighted_tsne/film_space_2d.csv --out results/sncp/real_weighted_tsne
"""

import argparse
import ast
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.sncp import plots
from experiments.sncp.sampler import (
    Data,
    Hyper,
    eta_at,
    run_chain,
    sample_log_gamma,
    split_rhat,
)

LISTS = Path("data/processed/preference_lists_top10.csv")
POSITIONS = Path("results/dimensionality_reduction/AE_A/film_space_2d.csv")
OUT = Path("results/sncp/real")
L_REAL = 10
LANDMARKS = {
    "The Shawshank Redemption": 318,
    "Star Wars": 260,
    "Toy Story": 1,
    "Pulp Fiction": 296,
}

# Prior on the mothers in standardised coordinates. tau: centre of the map, spread 1 (the map's standard
# deviation). sigma2: IG(4, 0.15), prior mean 0.05 (sigma about 0.22, the size of a genre island), tighter
# than in the simulation so that switched-off mothers do not spread a haze over the map. a0 / L = 0.1:
# sparse jumps. The total prior mass a0 / b0 sets the scale of eta: calibrated with --step prior.
A0 = 1.0
TOTAL_MASS = 300.0  # chosen with the prior predictive check, see prior_predictive.png


def real_hyper(total_mass=TOTAL_MASS):
    return Hyper(
        a0=A0, b0=A0 / total_mass, tau0=(0.0, 0.0), s0=1.0, a_sigma=4.0, b_sigma=0.15
    )


# ------------------------------------------------------------------------------------------- data
def load(lists_path=LISTS, positions_path=POSITIONS):
    pos = pd.read_csv(positions_path)
    prefs = pd.read_csv(lists_path)
    index = {m: i for i, m in enumerate(pos.movieId)}
    raw = [ast.literal_eval(r) for r in prefs.top_movies]
    m = max(len(r) for r in raw)
    lists = np.full((len(raw), m), -1)
    dropped = 0
    for u, r in enumerate(raw):
        kept = [index[mid] for mid in r if mid in index]
        dropped += len(r) - len(kept)
        lists[u, : len(kept)] = kept
    xy = pos[["x", "y"]].to_numpy(float)
    centre = xy.mean(0)
    scale = np.sqrt(
        ((xy - centre) ** 2).sum(1).mean() / 2
    )  # one common sd: kernels stay circular
    x = (xy - centre) / scale
    print(
        f"{len(pos)} films with a position, {len(lists)} lists; {dropped} list entries dropped "
        f"(films without a position) in {(lists < 0).any(1).sum()} lists"
    )
    return pos, Data(lists, x), centre, scale


# ------------------------------------------------------------------------------------------- prior predictive
def draw_prior_lists(data, hyper, L, rng):
    """One draw from the prior predictive: mothers, eta at the films, weights, then N top-m lists."""
    gamma = rng.gamma(hyper.a0 / L, 1 / hyper.b0, size=L)
    tau = np.asarray(hyper.tau0) + hyper.s0 * rng.standard_normal((L, data.d))
    sigma2 = 1 / rng.gamma(hyper.a_sigma, 1 / hyper.b_sigma, size=L)
    eta = np.maximum(eta_at(data.x, gamma, tau, sigma2), 1e-300)
    logw = sample_log_gamma(eta, np.ones_like(eta), rng)
    scores = logw[None, :] + rng.gumbel(size=(data.N, data.J))
    lists = np.argpartition(-scores, data.m, axis=1)[:, : data.m]
    counts = np.bincount(lists.ravel(), minlength=data.J)
    return (counts > 0).sum(), counts.max(), (counts == 1).sum()


def prior_predictive(data, args):
    obs_counts = data.n
    observed = ((obs_counts > 0).sum(), obs_counts.max(), (obs_counts == 1).sum())
    print(
        f"observed: {observed[0]} distinct films in the lists, the most frequent in {observed[1]} lists, "
        f"{observed[2]} films in exactly one list"
    )
    masses = [10, 30, 100, 300, 1000, 3000, 10000]
    rng = np.random.default_rng(2026)
    rows = []
    print(
        "total prior mass a0/b0 | distinct films: median [10%, 90%] | largest count | films in one list"
    )
    for mass in masses:
        stats = np.array(
            [
                draw_prior_lists(data, real_hyper(mass), L_REAL, rng)
                for _ in range(args.draws)
            ]
        )
        q = np.quantile(stats, [0.1, 0.5, 0.9], axis=0)
        rows.append((mass, q))
        print(
            f"{mass:>22} | {q[1, 0]:6.0f} [{q[0, 0]:.0f}, {q[2, 0]:.0f}] | {q[1, 1]:5.0f} [{q[0, 1]:.0f}, "
            f"{q[2, 1]:.0f}] | {q[1, 2]:5.0f} [{q[0, 2]:.0f}, {q[2, 2]:.0f}]"
        )
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    names = [
        "distinct films in the lists",
        "lists containing the most frequent film",
        "films in exactly one list",
    ]
    for k, ax in enumerate(axes):
        med = [q[1, k] for _, q in rows]
        ax.fill_between(
            masses,
            [q[0, k] for _, q in rows],
            [q[2, k] for _, q in rows],
            color="#C9D9EE",
            lw=0,
        )
        ax.plot(
            masses,
            med,
            "o-",
            color="#184F95",
            ms=4,
            label="prior predictive: median, 10–90%",
        )
        ax.axhline(observed[k], color="#C0392B", lw=1.2, label="observed")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("total prior mass a0 / b0 (scale of η)")
        ax.set_title(names[k], loc="left", fontsize=10)
        plots.clean(ax)
    axes[0].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "prior_predictive.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------------------------------- fit
@dataclass
class FitConfig:
    iters: int
    burn: int
    thin: int
    total_mass: float


def _chain(job):
    """One chain in its own process (for multiprocessing)."""
    seed, cfg, lists, x, grid, trace_points = job
    data = Data(lists, x)
    return run_chain(
        data,
        L_REAL,
        real_hyper(cfg["total_mass"]),
        cfg["iters"],
        cfg["burn"],
        seed,
        grid=grid,
        trace_points=trace_points,
        thin=cfg["thin"],
        dtype=np.float32,
    )


def fit(pos, data, scale, centre, args):
    cfg = asdict(FitConfig(args.iters, args.burn, args.thin, args.total_mass))
    lo, hi = data.x.min(0) - 0.2, data.x.max(0) + 0.2
    g0, g1 = np.linspace(lo[0], hi[0], 90), np.linspace(lo[1], hi[1], 90)
    gx, gy = np.meshgrid(g0, g1)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    # traces of eta at the positions of a few well-known films
    landmarks = LANDMARKS
    rows = [pos.index[pos.movieId == mid][0] for mid in landmarks.values()]
    trace_points = data.x[rows]

    seeds = np.random.SeedSequence(1234).spawn(args.chains)
    jobs = [(s, cfg, data.lists, data.x, grid, trace_points) for s in seeds]
    t0 = time.time()
    with mp.get_context().Pool(
        min(args.workers, args.chains)
    ) as pool:  # fork on Linux, spawn on macOS
        chains = pool.map(_chain, jobs)
    print(
        f"SNCP: {args.chains} chains x {args.iters} iterations in {time.time() - t0:.0f} s"
    )
    r = {k: np.stack([c[k] for c in chains]) for k in chains[0]}

    # base model of Caron, Teh & Murphy on the same films and lists: w_j ~ Gamma(alpha / M, 1) independent
    t0 = time.time()
    alpha = 10.0
    base = [
        run_chain(
            data,
            1,
            Hyper(),
            args.iters_base,
            args.burn_base,
            s,
            fixed_eta=np.full(data.J, alpha / data.J),
            thin=args.thin,
            dtype=np.float32,
        )
        for s in np.random.SeedSequence(99).spawn(2)
    ]
    rb = {k: np.stack([c[k] for c in base]) for k in ("p", "p_mean")}
    print(f"base model: 2 chains in {time.time() - t0:.0f} s")

    np.savez_compressed(
        OUT / "posterior.npz",
        p=r["p"],
        eta=r["eta"],
        p_mean=r["p_mean"],
        eta_mean=r["eta_mean"],
        gamma=r["gamma"],
        tau=r["tau"],
        sigma2=r["sigma2"],
        accept=r["accept"],
        eta_grid_norm_mean=r["eta_grid_norm_mean"],
        eta_trace_norm=r["eta_trace_norm"],
        grid_x=gx * scale + centre[0],
        grid_y=gy * scale + centre[1],
        base_p=rb["p"],
        base_p_mean=rb["p_mean"],
        movieId=pos.movieId.to_numpy(),
        config=str(cfg),
    )
    summarise(
        pos, data, r, rb, gx * scale + centre[0], gy * scale + centre[1], landmarks
    )


# ------------------------------------------------------------------------------------------- summaries
def rank_corr(a, b):
    ra, rb_ = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb_)[0, 1]


def neighbour_popularity(x, n, k=10, block=1000):
    """Is popularity smooth on the map? Rank correlation between a film's number of lists and the mean over
    its k nearest films (0 = the map says nothing about popularity), and the share of ranked films among the
    neighbours of ranked and of never-ranked films."""
    idx = []
    for i in range(0, len(x), block):
        d = ((x[i : i + block, None, :] - x[None, :, :]) ** 2).sum(-1)
        d[np.arange(d.shape[0]), np.arange(i, i + d.shape[0])] = np.inf
        idx.append(np.argpartition(d, k, axis=1)[:, :k])
    idx = np.concatenate(idx)
    frac = (n[idx] > 0).mean(1)
    return rank_corr(n, n[idx].mean(1)), frac[n > 0].mean(), frac[n == 0].mean()


def summarise(pos, data, r, rb, GX, GY, landmarks):
    p = r["p"].reshape(-1, data.J).astype(float)
    p_mean = r["p_mean"].mean(0)
    lo, hi = np.quantile(p, [0.025, 0.975], axis=0)
    pb_mean = rb["p_mean"].mean(0)
    share = r["eta"] / r["eta"].sum(-1, keepdims=True)
    ranked = data.n > 0

    # convergence on label-free quantities
    rh_p = split_rhat(r["p"].astype(float)[..., ranked])
    rh_eta = split_rhat(share.astype(float))
    rh_tr = split_rhat(r["eta_trace_norm"])
    print(
        f"split R-hat, normalised weights of the {ranked.sum()} ranked films: median {np.median(rh_p):.3f}, "
        f"max {rh_p.max():.3f}; normalised eta at all films: median {np.median(rh_eta):.3f}, max {rh_eta.max():.3f}"
    )
    print(
        "acceptance (gamma, tau, sigma2), mean over chains and mothers:",
        np.round(r["accept"].mean((0, 1)), 2),
    )
    gam = r["gamma"].reshape(-1, r["gamma"].shape[-1])
    shares = np.sort(gam / gam.sum(1, keepdims=True), axis=1)[:, ::-1]
    print(
        "share of the total jump of the largest mothers (posterior mean):",
        np.round(shares.mean(0)[:6], 3),
    )

    films = pd.DataFrame(
        dict(
            movieId=pos.movieId,
            title=pos.title,
            n_lists=data.n,
            p_mean=p_mean,
            p_lo=lo,
            p_hi=hi,
            p_base=pb_mean,
            eta_share=share.reshape(-1, data.J).mean(0),
        )
    )
    films.sort_values("p_mean", ascending=False).to_csv(OUT / "films.csv", index=False)

    print(
        f"ranked films: rank correlation of SNCP and base-model weights {rank_corr(p_mean[ranked], pb_mean[ranked]):.3f}"
    )
    top = films[ranked].sort_values("p_mean", ascending=False).head(10)
    print("top 10 ranked films (SNCP p_mean %, base %):")
    for _, f in top.iterrows():
        print(
            f"   {f.title[:40]:<40} {100 * f.p_mean:.3f}  base {100 * f.p_base:.3f}  (in {f.n_lists} lists)"
        )
    never = films[~ranked]
    spread = np.log10(never.p_mean.quantile(0.9) / never.p_mean.quantile(0.1))
    print(
        f"never-ranked films ({len(never)}): base model gives all of them the same weight "
        f"({100 * never.p_base.mean():.5f}%); SNCP spreads them over {spread:.1f} decades (10%–90%)"
    )
    print("never-ranked films with the largest predicted weight:")
    for _, f in never.sort_values("p_mean", ascending=False).head(15).iterrows():
        print(
            f"   {f.title[:45]:<45} {100 * f.p_mean:.4f}%  [{100 * f.p_lo:.4f}, {100 * f.p_hi:.4f}]"
        )

    rho, f_r, f_n = neighbour_popularity(data.x, data.n)
    print(
        f"is popularity smooth on the map? rank correlation between a film's number of lists and the mean of "
        f"its 10 nearest films {rho:.3f}; ranked films among the neighbours of a ranked film {f_r:.1%}, "
        f"of a never-ranked film {f_n:.1%}"
    )

    # figure 1: eta at the films (a grid would show bumps in empty parts of the map, where mothers with no
    # films under them cost nothing), next to the number of lists
    xy = pos[["x", "y"]].to_numpy()
    eta_film = share.reshape(-1, data.J).mean(0)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    order = np.argsort(eta_film)
    sc = axes[0].scatter(
        *xy[order].T,
        c=eta_film[order] * data.J,
        s=4,
        cmap="viridis",
        lw=0,
        norm=plt.matplotlib.colors.LogNorm(),
    )
    fig.colorbar(
        sc, ax=axes[0], shrink=0.85, label="posterior mean of η(x_j) / mean over films"
    )
    axes[0].set_title(
        "η at each film, relative to the average film (1 = average)",
        loc="left",
        fontsize=10,
    )
    axes[1].scatter(
        *xy[~ranked].T, s=1, color="#B8B6AE", alpha=0.5, lw=0, label="never ranked"
    )
    axes[1].scatter(
        *xy[ranked].T,
        s=3 + data.n[ranked] / 2,
        color="#EB6834",
        alpha=0.7,
        lw=0,
        label="ranked (size = number of lists)",
    )
    axes[1].legend(loc="lower left", fontsize=8)
    axes[1].set_title(
        f"What the lists show (neighbour rank correlation {rho:.2f})",
        loc="left",
        fontsize=10,
    )
    for ax in axes:
        ax.set_aspect("equal")
        for name, mid in landmarks.items():
            i = np.flatnonzero(pos.movieId == mid)[0]
            ax.annotate(
                name,
                xy[i],
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#52514E", lw=0.4),
            )
    fig.suptitle("Real data, first run of the SNCP model (L = 10)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "eta_map.png", dpi=140)
    plt.close(fig)

    # figure 2: never-ranked films, SNCP vs base model
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    bins = np.logspace(
        np.log10(max(never.p_mean.min(), 1e-12)), np.log10(films.p_mean.max()), 60
    )
    axes[0].hist(
        never.p_mean, bins=bins, color="#184F95", alpha=0.85, label="never ranked: SNCP"
    )
    axes[0].hist(
        films[ranked].p_mean,
        bins=bins,
        color="#EB6834",
        alpha=0.6,
        label="ranked: SNCP",
    )
    axes[0].axvline(
        never.p_base.mean(),
        color="#0B0B0B",
        lw=1.2,
        ls="--",
        label="never ranked: base model (all equal)",
    )
    axes[0].set_xscale("log")
    axes[0].set_xlabel("posterior mean of the normalised weight")
    axes[0].set_ylabel("films")
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_title(
        "Never-ranked films get different weights", loc="left", fontsize=10
    )
    plots.clean(axes[0], "y")
    sc = axes[1].scatter(
        *xy[~ranked].T, c=np.log10(never.p_mean), s=3, cmap="viridis", lw=0
    )
    fig.colorbar(sc, ax=axes[1], label="log10 predicted weight")
    axes[1].set_aspect("equal")
    axes[1].set_title(
        "Predicted weight of the never-ranked films on the map", loc="left", fontsize=10
    )
    fig.tight_layout()
    fig.savefig(OUT / "never_ranked.png", dpi=140)
    plt.close(fig)

    # figure 3: diagnostics
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (k, name) in zip(axes.ravel()[:4], enumerate(landmarks)):
        plots.traces(
            ax,
            r["eta_trace_norm"][:, :, k],
            f"normalised η at {name} (R-hat {rh_tr[k]:.3f})",
        )
    axes[1, 1].axis("off")
    ax = axes[1, 2]
    ax.hist(rh_p, bins=40, color="#184F95", alpha=0.8, label="p_j, ranked films")
    ax.hist(
        rh_eta, bins=40, color="#EB6834", alpha=0.6, label="normalised η_j, all films"
    )
    ax.axvline(1.01, color="#0B0B0B", lw=0.8, ls="--")
    ax.set_xlabel("split R-hat")
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("Convergence", loc="left", fontsize=10)
    plots.clean(ax, "y")
    fig.tight_layout()
    fig.savefig(OUT / "diagnostics.png", dpi=140)
    plt.close(fig)


def main():
    global OUT
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--step", choices=("prior", "fit", "summary"), required=True)
    parser.add_argument("--lists", type=Path, default=LISTS)
    parser.add_argument("--positions", type=Path, default=POSITIONS)
    parser.add_argument(
        "--draws",
        type=int,
        default=20,
        help="prior predictive draws per value of the mass",
    )
    parser.add_argument("--total-mass", type=float, default=TOTAL_MASS)
    parser.add_argument("--iters", type=int, default=6000)
    parser.add_argument("--burn", type=int, default=2000)
    parser.add_argument("--thin", type=int, default=10)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    parser.add_argument("--iters-base", type=int, default=3000)
    parser.add_argument("--burn-base", type=int, default=1000)
    parser.add_argument(
        "--out", type=Path, default=OUT, help="output folder (one per map)"
    )
    args = parser.parse_args()
    OUT = args.out
    OUT.mkdir(parents=True, exist_ok=True)
    pos, data, centre, scale = load(args.lists, args.positions)
    if args.step == "prior":
        prior_predictive(data, args)
    elif args.step == "fit":
        fit(pos, data, scale, centre, args)
    else:
        z = np.load(OUT / "posterior.npz")
        r = {
            k: z[k]
            for k in (
                "p",
                "eta",
                "p_mean",
                "eta_mean",
                "gamma",
                "accept",
                "eta_grid_norm_mean",
                "eta_trace_norm",
            )
        }
        summarise(
            pos,
            data,
            r,
            dict(p_mean=z["base_p_mean"]),
            z["grid_x"],
            z["grid_y"],
            LANDMARKS,
        )
    print("outputs in", OUT)


if __name__ == "__main__":
    main()

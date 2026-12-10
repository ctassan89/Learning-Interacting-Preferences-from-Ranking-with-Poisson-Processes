"""Validation of the full sampler on simulated data (step 4 of the plan).

    python -m experiments.sncp.validate --exp L          # same data, L = 3, 5, 10 mothers
    python -m experiments.sncp.validate --exp coverage   # coverage of the intervals over several datasets
    python -m experiments.sncp.validate --exp scenarios  # harder settings: fewer users, closer genres
    python -m experiments.sncp.validate --exp hidden     # films never seen in the lists: SNCP vs base model

Each experiment prints a table and writes a figure in results/sncp/validation/. All comparisons use
label-free, scale-free quantities: normalised weights p_j = w_j / sum w, and eta normalised over the films.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.sncp import plots
from experiments.sncp.sampler import Data, Hyper, eta_at, kernel, run_chains, split_rhat
from experiments.sncp.simulate import GAMMA, SIGMA2, TAU, sample_lists, simulate

OUT = Path("results/sncp/validation")
GX, GY, GRID = plots.grid_points(0.0, 5.0, n=70)

# harder settings: genres about four kernel widths apart instead of nine, and/or 100 users instead of 500
TAU_CLOSE = np.array([[1.8, 1.8], [3.0, 1.9], [2.4, 2.9]])
SCENARIOS = {
    "baseline": dict(),
    "100 users": dict(n_users=100),
    "close genres": dict(tau=TAU_CLOSE, check_separation=False),
    "close + 100 users": dict(tau=TAU_CLOSE, check_separation=False, n_users=100),
}


# ------------------------------------------------------------------------------------------- fit + metrics
def fit(sim, L, iters, burn, chains=4, seed=1234, trace_points=None):
    data = Data(sim["lists"], sim["x"])
    t0 = time.time()
    r = run_chains(data, L, Hyper(), iters, burn, n_chains=chains, seed=seed, grid=GRID,
                   trace_points=sim["tau"] if trace_points is None else trace_points)
    r["seconds"] = time.time() - t0
    return data, r


def coverage(true, draws):
    flat = draws.reshape(-1, draws.shape[-1])
    lo, hi = np.quantile(flat, [0.025, 0.975], axis=0)
    return np.mean((lo <= true) & (true <= hi))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


def active_mothers(r, data, threshold=0.01):
    """Number of mothers carrying more than `threshold` of eta at the films, in each draw."""
    gam, tau, s2 = (r[k].reshape(-1, *r[k].shape[2:]) for k in ("gamma", "tau", "sigma2"))
    L = gam.shape[1]
    mass = np.stack([gam[:, l] * np.array([kernel(data.x, tau[i, l], s2[i, l]).sum() for i in range(len(gam))])
                     for l in range(L)], axis=1)
    return (mass / mass.sum(1, keepdims=True) > threshold).sum(1)


def metrics(sim, data, r):
    """Scale-free summary of one fit against the truth."""
    p_true = sim["w"] / sim["w"].sum()
    share = r["eta"] / r["eta"].sum(-1, keepdims=True)
    share_true = sim["eta"] / sim["eta"].sum()
    true_map = eta_at(GRID, sim["gamma"], sim["tau"], sim["sigma2"])
    true_map /= sim["eta"].sum()
    post_map = r["eta_grid_norm_mean"].mean(0)
    genres = []
    for g in range(len(sim["gamma"])):
        s = sim["genre"] == g
        d = share[..., s].sum(-1)
        lo, hi = np.quantile(d, [0.025, 0.975])
        genres.append(dict(true=share_true[s].sum(), mean=d.mean(), lo=lo, hi=hi,
                           covered=lo <= share_true[s].sum() <= hi, rhat=split_rhat(d)))
    act = active_mothers(r, data)
    return dict(
        p_corr=np.corrcoef(r["p"].reshape(-1, data.J).mean(0), p_true)[0, 1],
        p_cov=coverage(p_true, r["p"]),
        p_rhat=split_rhat(r["p"]).max(),
        map_corr=np.corrcoef(post_map, true_map)[0, 1],
        genres=genres,
        three_active=np.mean(act == len(sim["gamma"])),
        active=act,
        post_map=post_map,
        true_map=true_map,
        seconds=r["seconds"],
    )


def print_row(name, m):
    g = " / ".join(f"{x['mean']:.1%}" for x in m["genres"])
    gt = " / ".join(f"{x['true']:.1%}" for x in m["genres"])
    cov = sum(x["covered"] for x in m["genres"])
    print(f"{name:<18} p corr {m['p_corr']:.3f}  p cov {m['p_cov']:4.0%}  R-hat p {m['p_rhat']:.3f}  "
          f"map corr {m['map_corr']:.3f}  genre shares {g} (true {gt}, {cov}/3 covered, "
          f"R-hat ≤ {max(x['rhat'] for x in m['genres']):.3f})  true number of mothers active in "
          f"{m['three_active']:.0%} of draws  [{m['seconds']:.0f} s]")


def map_row(fig, axes, maps, titles, xs, taus):
    vmax = max(mp.max() for mp in maps)
    for ax, mp, title, x, tau in zip(axes, maps, titles, xs, taus):
        plots.eta_map(ax, fig, mp, GX, GY, x, tau, title, vmax)


# ------------------------------------------------------------------------------------------- experiments
def exp_L(args):
    """Same data, more and more mothers: the extra ones should switch off and the results not change."""
    print("\n=== L: the same data with L = 3, 5, 10 mothers (truth: 3) ===")
    sim = simulate()
    res = {}
    for L in args.L_values:
        data, r = fit(sim, L, args.iters, args.burn)
        res[L] = metrics(sim, data, r)
        print_row(f"L = {L}", res[L])
    fig, axes = plt.subplots(2, len(res) + 1, figsize=(4.2 * (len(res) + 1), 8))
    maps = [res[next(iter(res))]["true_map"]] + [m["post_map"] for m in res.values()]
    map_row(fig, axes[0], maps, ["Truth"] + [f"Posterior mean, L = {L}" for L in res],
            [sim["x"]] * len(maps), [sim["tau"]] * len(maps))
    axes[1, 0].axis("off")
    for ax, (L, m) in zip(axes[1, 1:], res.items()):
        vals, cnt = np.unique(m["active"], return_counts=True)
        ax.bar(vals, cnt / cnt.sum(), color="#184F95", width=0.7)
        ax.set_xticks(range(1, L + 1))
        ax.set_xlabel("mothers carrying > 1% of η")
        ax.set_ylabel("share of draws")
        ax.set_title(f"L = {L}", loc="left", fontsize=10)
        plots.clean(ax, "y")
    fig.suptitle("Normalised η: the same data fitted with different numbers of mothers", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "L_sensitivity.png", dpi=140)
    plt.close(fig)


def exp_coverage(args):
    """Several datasets from the same truth (new films, weights and lists each time): average coverage."""
    print(f"\n=== Coverage over {args.datasets} simulated datasets (L = 5, {args.chains_cov} chains) ===")
    rows = []
    for k in range(args.datasets):
        sim = simulate(seed=100 + k)
        data, r = fit(sim, 5, args.iters_cov, args.burn_cov, chains=args.chains_cov, seed=k)
        m = metrics(sim, data, r)
        rows.append(m)
        print_row(f"dataset {k + 1}", m)
    p_cov = np.array([m["p_cov"] for m in rows])
    g_cov = np.array([[g["covered"] for g in m["genres"]] for m in rows])
    print(f"\nmean coverage of the normalised weights: {p_cov.mean():.1%} (range {p_cov.min():.0%}–{p_cov.max():.0%})")
    print(f"genre shares inside their 95% interval: {g_cov.sum()} of {g_cov.size} "
          f"(by genre: {', '.join(str(int(c)) for c in g_cov.sum(0))} of {len(rows)})")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].bar(np.arange(1, len(rows) + 1), p_cov, color="#184F95")
    axes[0].axhline(0.95, color=plots.INK, lw=0.8, ls="--")
    axes[0].set_ylim(0.8, 1.0)
    axes[0].set_xlabel("dataset")
    axes[0].set_title("Coverage of the 95% intervals of p_j", loc="left", fontsize=10)
    plots.clean(axes[0], "y")
    for g in range(3):
        tr = np.array([m["genres"][g]["true"] for m in rows])
        mean = np.array([m["genres"][g]["mean"] for m in rows])
        lo = np.array([m["genres"][g]["lo"] for m in rows])
        hi = np.array([m["genres"][g]["hi"] for m in rows])
        axes[1].errorbar(tr, mean, yerr=[mean - lo, hi - mean], fmt="o", ms=4, lw=0.7,
                         color=plots.GENRE_COLORS[g], label=f"genre {g + 1} (γ = {GAMMA[g]:g})")
    lim = (0.01, 1.0)
    axes[1].plot(lim, lim, ls="--", color=plots.INK2, lw=0.7)
    axes[1].set_xscale("log")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("true share of η")
    axes[1].set_ylabel("posterior mean and 95% interval")
    axes[1].set_title("Share of η by genre, one point per dataset", loc="left", fontsize=10)
    axes[1].legend(fontsize=8, frameon=False)
    plots.clean(axes[1])
    fig.tight_layout()
    fig.savefig(OUT / "coverage.png", dpi=140)
    plt.close(fig)


def exp_scenarios(args):
    """Harder settings: 100 users instead of 500, genres four kernel widths apart, and both."""
    print("\n=== Scenarios (L = 5) ===")
    res, sims = {}, {}
    for name, kw in SCENARIOS.items():
        sims[name] = simulate(**kw)
        data, r = fit(sims[name], 5, args.iters, args.burn)
        res[name] = metrics(sims[name], data, r)
        print_row(name, res[name])
    fig, axes = plt.subplots(2, len(res), figsize=(4.2 * len(res), 8))
    for j, (name, m) in enumerate(res.items()):
        vmax = max(m["true_map"].max(), m["post_map"].max())
        plots.eta_map(axes[0, j], fig, m["true_map"], GX, GY, sims[name]["x"], sims[name]["tau"],
                      f"{name}: truth", vmax)
        plots.eta_map(axes[1, j], fig, m["post_map"], GX, GY, sims[name]["x"], sims[name]["tau"],
                      f"{name}: posterior mean", vmax)
    fig.suptitle("Normalised η in harder settings (L = 5)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "scenarios.png", dpi=140)
    plt.close(fig)


def exp_hidden(args):
    """Films never seen in the lists ('new films'): predict their weight from their position.

    Pick 5 films per genre, take them out of the lists (lists drawn from Plackett–Luce on the other films,
    which by Luce's axiom is the same as removing them from full rankings), fit the model on the visible
    films only, and predict each hidden film from eta at its position: w_y ~ Gamma(eta(y), 1). The base
    model (independent Gamma(alpha / M, b) weights) gives every hidden film the same prediction."""
    print("\n=== Hidden films: prediction from the position alone (L = 5) ===")
    sim = simulate()
    rng = np.random.default_rng(7)
    hidden = np.concatenate([rng.choice(np.flatnonzero(sim["genre"] == g), 5, replace=False) for g in range(3)])
    visible = np.setdiff1d(np.arange(len(sim["w"])), hidden)
    lists = visible[sample_lists(sim["w"][visible], sim["n_users"], sim["m"], np.random.default_rng(8))]
    vis = dict(sim, x=sim["x"][visible], w=sim["w"][visible], eta=sim["eta"][visible],
               genre=sim["genre"][visible], lists=np.searchsorted(visible, lists))
    data, r = fit(vis, 5, args.iters, args.burn, trace_points=sim["x"][hidden])

    # predictive draws of each hidden film's weight, relative to the visible films' total weight
    eta_h = r["eta_trace"].reshape(-1, len(hidden))  # eta at the hidden positions, per draw
    w_h = np.random.default_rng(9).gamma(np.maximum(eta_h, 1e-300), 1.0)
    rel = w_h / r["w"].reshape(-1, data.J).sum(1, keepdims=True)
    true_rel = sim["w"][hidden] / sim["w"][visible].sum()
    mean, lo, hi = rel.mean(0), *np.quantile(rel, [0.025, 0.975], axis=0)
    inside = (lo <= true_rel) & (true_rel <= hi)
    rho = spearman(mean, true_rel)

    # base model (Caron, Teh & Murphy): independent Gamma(alpha / M, 1) weights, alpha = 10, M = all films;
    # a hidden film gets a prior draw, the same distribution for every one of them
    alpha, M = 10.0, len(sim["w"])
    rb = run_chains(data, 1, Hyper(), 4000, 2000, fixed_eta=np.full(data.J, alpha / M))
    wb = rb["w"].reshape(-1, data.J).sum(1)
    rel_b = np.random.default_rng(10).gamma(alpha / M, 1.0, size=len(wb)) / wb
    b_mean, b_lo, b_hi = rel_b.mean(), *np.quantile(rel_b, [0.025, 0.975])

    def log_err(pred):
        return np.median(np.abs(np.log10(pred) - np.log10(true_rel)))

    print(f"{len(hidden)} hidden films, predicted weight relative to the visible films' total:")
    print(f"  SNCP:       rank correlation with the truth {rho:.2f}; median |log10 error| of the mean "
          f"{log_err(mean):.2f}; truth inside the 95% interval for {inside.sum()} of {len(hidden)}; "
          f"median interval width {np.median(np.log10(hi / np.maximum(lo, 1e-12))):.1f} decades")
    print(f"  base model: one prediction for all, mean {b_mean:.4f} [95%: {b_lo:.1e}, {b_hi:.4f}]; rank correlation 0; "
          f"median |log10 error| {log_err(np.full(len(hidden), b_mean)):.2f}; width "
          f"{np.log10(b_hi / max(b_lo, 1e-300)):.0f} decades")
    print("film  genre  true relative weight  predicted mean [95% interval]")
    for i, j in enumerate(hidden):
        print(f"  {j:3d}    {sim['genre'][j] + 1}     {true_rel[i]:.4f}            {mean[i]:.4f} [{lo[i]:.4f}, {hi[i]:.4f}]")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    m = metrics(vis, data, r)
    plots.eta_map(axes[0], fig, m["post_map"], GX, GY, sim["x"][visible], sim["tau"],
                  "Posterior mean of normalised η; hidden films circled")
    axes[0].scatter(*sim["x"][hidden].T, s=60, facecolors="none", edgecolors="#C0392B", lw=1.2)
    ax = axes[1]
    for g in range(3):
        s = sim["genre"][hidden] == g
        ax.errorbar(true_rel[s], mean[s], yerr=[mean[s] - lo[s], hi[s] - mean[s]], fmt="o", ms=5, lw=0.8,
                    color=plots.GENRE_COLORS[g], label=f"genre {g + 1}")
    lim = (min(true_rel.min(), lo[lo > 0].min()) / 2, max(true_rel.max(), hi.max(), b_hi) * 2)
    ax.axhspan(max(b_lo, lim[0]), b_hi, color="#B8B6AE", alpha=0.25, lw=0)
    ax.axhline(b_mean, color=plots.INK2, lw=1.0, ls=":", label="base model: same for every film (mean, 95% band)")
    ax.plot(lim, lim, ls="--", color=plots.INK2, lw=0.7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true weight / total weight of the visible films")
    ax.set_ylabel("predicted from η(position), 95% interval")
    ax.set_title(f"Hidden films: rank correlation {rho:.2f}, {inside.sum()}/{len(hidden)} inside", loc="left",
                 fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    plots.clean(ax)
    fig.tight_layout()
    fig.savefig(OUT / "hidden_films.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--exp", choices=("L", "coverage", "scenarios", "hidden"))
    parser.add_argument("--iters", type=int, default=16000)
    parser.add_argument("--burn", type=int, default=6000)
    parser.add_argument("--L-values", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--datasets", type=int, default=10)
    parser.add_argument("--iters-cov", type=int, default=8000)
    parser.add_argument("--burn-cov", type=int, default=3000)
    parser.add_argument("--chains-cov", type=int, default=2)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    experiments = dict(L=exp_L, coverage=exp_coverage, scenarios=exp_scenarios, hidden=exp_hidden)
    for name, f in experiments.items():
        if args.exp in (None, name):
            f(args)
    print("\nfigures in", OUT)


if __name__ == "__main__":
    main()

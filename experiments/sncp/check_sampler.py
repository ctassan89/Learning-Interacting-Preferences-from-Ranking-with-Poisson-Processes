"""Test the sampler one block at a time against the simulated truth (results/sncp/simulated/truth.npz).

    python -m experiments.sncp.check_sampler --block 1     # Z and w, mothers fixed at the truth
    python -m experiments.sncp.check_sampler --block 2     # mothers, w fixed at the truth
    python -m experiments.sncp.check_sampler --block 3     # full sampler from the lists only, L = 5
    python -m experiments.sncp.check_sampler               # all three

Each block prints its checks and writes a figure in results/sncp/checks/. The truth is created with
experiments.sncp.simulate if it is missing.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from experiments.sncp import plots
from experiments.sncp.sampler import Data, Hyper, eta_at, kernel, run_chains, split_rhat
from experiments.sncp.simulate import simulate

TRUTH = Path("results/sncp/simulated/truth.npz")
OUT = Path("results/sncp/checks")


def load_truth(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **simulate())
    return {k: v for k, v in np.load(path).items()}


def interval(draws, q=(0.025, 0.975)):
    flat = draws.reshape(-1, *draws.shape[2:])
    return flat.mean(0), *np.quantile(flat, q, axis=0)


def coverage(true, draws):
    _, lo, hi = interval(draws)
    return np.mean((lo <= true) & (true <= hi))


def block1(t, data, hyper, args):
    """Steps 1 and 3 (Z, w) with eta fixed at the truth: recover the weights."""
    print("\n=== Block 1: Z and w, mothers fixed at the truth ===")
    r = run_chains(data, len(t["gamma"]), hyper, args.iters, args.burn, fixed_eta=t["eta"])
    p_true = t["w"] / t["w"].sum()
    never = data.n == 0
    print(f"95% intervals covering the true weight:            {coverage(t['w'], r['w']):.0%} of {data.J} films")
    print(f"95% intervals covering the true normalised weight: {coverage(p_true, r['p']):.0%}")
    print(f"largest split R-hat (normalised weights):          {split_rhat(r['p']).max():.4f}")
    mean, lo, hi = interval(r["w"])
    print(f"films in no list ({never.sum()}): true w, posterior mean [95% interval], eta")
    for j in np.flatnonzero(never):
        print(f"   film {j:2d}: {t['w'][j]:7.3f}   {mean[j]:7.3f} [{lo[j]:.3f}, {hi[j]:.3f}]   eta {t['eta'][j]:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    plots.weight_recovery(axes[0], t["w"], r["w"], t["genre"], data.n, "Weights w_j")
    plots.weight_recovery(axes[1], p_true, r["p"], t["genre"], data.n, "Normalised weights p_j")
    fig.suptitle("Block 1: Z and w with the mothers fixed at the truth", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "block1_weights.png", dpi=150)
    plt.close(fig)


def matched_mothers(t, r):
    """For each true mother and each draw, the posterior mother closest to it (labels can switch)."""
    tau = r["tau"].reshape(-1, *r["tau"].shape[2:])  # (draws, L, d)
    gamma, sigma2 = r["gamma"].reshape(len(tau), -1), r["sigma2"].reshape(len(tau), -1)
    rows = []
    for l, tt in enumerate(t["tau"]):
        idx = np.argmin(((tau - tt) ** 2).sum(-1), axis=1)
        pick = np.arange(len(tau))
        rows.append(dict(gamma=gamma[pick, idx], tau=tau[pick, idx], sigma=np.sqrt(sigma2[pick, idx])))
    return rows


def block2(t, data, hyper, args, gx, gy, grid):
    """Step 2 (mothers) with w fixed at the truth: recover eta. Target p(Lambda | w)."""
    print("\n=== Block 2: mothers, weights fixed at the truth ===")
    L = len(t["gamma"])
    r = run_chains(data, L, hyper, args.iters_mothers, args.burn_mothers, fixed_w=t["w"], grid=grid,
                   trace_points=t["tau"])
    eta_mean = r["eta"].reshape(-1, data.J).mean(0)
    rel = np.abs(eta_mean - t["eta"]) / t["eta"]
    print(f"eta at the films: correlation with the truth {np.corrcoef(eta_mean, t['eta'])[0, 1]:.3f}, "
          f"median relative error {np.median(rel):.0%}")
    print(f"95% intervals covering the true eta at the films: {coverage(t['eta'], r['eta']):.0%}")
    print("true mother -> matched posterior mother: mean [95% interval]")
    for l, m in enumerate(matched_mothers(t, r)):
        g, s, tau = m["gamma"], m["sigma"], m["tau"].mean(0)
        print(f"   {l + 1}: gamma {t['gamma'][l]:4.0f} -> {g.mean():6.2f} [{np.quantile(g, 0.025):.2f}, "
              f"{np.quantile(g, 0.975):.2f}]   sigma {np.sqrt(t['sigma2'][l]):.2f} -> {s.mean():.3f}   "
              f"tau {t['tau'][l]} -> ({tau[0]:.2f}, {tau[1]:.2f})")
    print(f"largest split R-hat (eta at the films): {split_rhat(r['eta']).max():.4f}")
    print("acceptance rates (gamma, tau, sigma2), mean over chains:\n", np.round(r["accept"].mean(0), 2))

    true_grid = eta_at(grid, t["gamma"], t["tau"], t["sigma2"])
    fig = plt.figure(figsize=(13, 8))
    ax1, ax2 = fig.add_subplot(2, 3, 1), fig.add_subplot(2, 3, 2)
    vmax = max(true_grid.max(), r["eta_grid_mean"].mean(0).max())
    plots.eta_map(ax1, fig, true_grid, gx, gy, data.x, t["tau"], "True η(x)", vmax)
    plots.eta_map(ax2, fig, r["eta_grid_mean"].mean(0), gx, gy, data.x, t["tau"], "Posterior mean of η(x)", vmax)
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.errorbar(t["eta"], eta_mean, yerr=np.abs(np.quantile(r["eta"].reshape(-1, data.J), [0.025, 0.975], 0)
                                                 - eta_mean), fmt="o", ms=3, lw=0.5, color="#184F95")
    lim = (0, t["eta"].max() * 1.15)
    ax3.plot(lim, lim, ls="--", color=plots.INK2, lw=0.7)
    ax3.set_xlabel("true η(x_j)")
    ax3.set_ylabel("posterior mean and 95% interval")
    ax3.set_title("η at the films", loc="left", fontsize=10)
    plots.clean(ax3)
    at_tau = eta_at(t["tau"], t["gamma"], t["tau"], t["sigma2"])
    for l in range(L):
        ax = fig.add_subplot(2, 3, 4 + l)
        plots.traces(ax, r["eta_trace"][:, :, l], f"η at true mother {l + 1} (γ = {t['gamma'][l]:g}), true {at_tau[l]:.1f}")
    fig.suptitle("Block 2: mothers with the weights fixed at the truth (L = 3)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "block2_eta.png", dpi=150)
    plt.close(fig)


def block3(t, data, hyper, args, gx, gy, grid):
    """Full sampler from the lists only, with more mothers than the truth: recover the normalised eta and p."""
    L = args.L
    print(f"\n=== Block 3: full sampler from the lists only, L = {L} (true: {len(t['gamma'])}) ===")
    r = run_chains(data, L, hyper, args.iters_full, args.burn_full, grid=grid, trace_points=t["tau"])
    p_true = t["w"] / t["w"].sum()
    eta_share_true = t["eta"] / t["eta"].sum()
    eta_share = r["eta"] / r["eta"].sum(-1, keepdims=True)
    p_mean = r["p"].reshape(-1, data.J).mean(0)
    print(f"normalised weights: correlation with the truth {np.corrcoef(p_mean, p_true)[0, 1]:.3f}, "
          f"95% coverage {coverage(p_true, r['p']):.0%}, largest R-hat {split_rhat(r['p']).max():.4f}")
    print(f"normalised eta at the films: correlation {np.corrcoef(eta_share.reshape(-1, data.J).mean(0), eta_share_true)[0, 1]:.3f}, "
          f"largest R-hat {split_rhat(eta_share).max():.4f}")
    print("share of eta (over the films) by genre: truth vs posterior mean [95% interval], R-hat")
    for g in range(len(t["gamma"])):
        s = t["genre"] == g
        share_g = eta_share[..., s].sum(-1)  # (chains, draws)
        post = share_g.ravel()
        print(f"   genre {g + 1}: {eta_share_true[s].sum():.1%} vs {post.mean():.1%} "
              f"[{np.quantile(post, 0.025):.1%}, {np.quantile(post, 0.975):.1%}], R-hat {split_rhat(share_g):.4f}")
    # mothers that carry eta: share of each mother's mass at the films
    gam = r["gamma"].reshape(-1, L)
    tau = r["tau"].reshape(-1, L, data.d)
    s2 = r["sigma2"].reshape(-1, L)
    mass = np.stack([gam[:, l] * np.array([kernel(data.x, tau[i, l], s2[i, l]).sum() for i in range(len(gam))])
                     for l in range(L)], axis=1)
    active = (mass / mass.sum(1, keepdims=True) > 0.01).sum(1)
    vals, cnt = np.unique(active, return_counts=True)
    print("mothers carrying more than 1% of eta: " + ", ".join(f"{v} in {c / cnt.sum():.0%} of draws"
                                                               for v, c in zip(vals, cnt)))
    print(f"scale: sum of eta at the films, truth {t['eta'].sum():.0f}, posterior mean {r['eta'].sum(-1).mean():.0f} "
          f"[{np.quantile(r['eta'].sum(-1), 0.025):.0f}, {np.quantile(r['eta'].sum(-1), 0.975):.0f}]")
    print("acceptance rates (gamma, tau, sigma2), mean over chains:\n", np.round(r["accept"].mean(0), 2))

    true_grid = eta_at(grid, t["gamma"], t["tau"], t["sigma2"]) / t["eta"].sum()
    post_grid = r["eta_grid_norm_mean"].mean(0)
    fig = plt.figure(figsize=(13, 8))
    vmax = max(true_grid.max(), post_grid.max())
    plots.eta_map(fig.add_subplot(2, 3, 1), fig, true_grid, gx, gy, data.x, t["tau"], "True η(x) / Σ_j η(x_j)", vmax)
    plots.eta_map(fig.add_subplot(2, 3, 2), fig, post_grid, gx, gy, data.x, t["tau"],
                  f"Posterior mean, L = {L}", vmax)
    plots.weight_recovery(fig.add_subplot(2, 3, 3), p_true, r["p"], t["genre"], data.n, "Normalised weights p_j")
    at_tau = eta_at(t["tau"], t["gamma"], t["tau"], t["sigma2"]) / t["eta"].sum()
    for l in range(len(t["gamma"])):
        plots.traces(fig.add_subplot(2, 3, 4 + l), r["eta_trace_norm"][:, :, l],
                     f"normalised η at true mother {l + 1}, true {at_tau[l]:.4f}")
    fig.suptitle(f"Block 3: full sampler from the lists only (L = {L}, true number of mothers 3)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / f"block3_full_L{L}.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--block", type=int, choices=(1, 2, 3))
    parser.add_argument("--truth", type=Path, default=TRUTH)
    parser.add_argument("--iters", type=int, default=4000, help="iterations per chain, block 1")
    parser.add_argument("--burn", type=int, default=2000)
    parser.add_argument("--iters-mothers", type=int, default=12000, help="iterations per chain, block 2")
    parser.add_argument("--burn-mothers", type=int, default=4000)
    parser.add_argument("--iters-full", type=int, default=16000, help="iterations per chain, block 3")
    parser.add_argument("--burn-full", type=int, default=6000)
    parser.add_argument("--L", type=int, default=5, help="number of mothers in block 3")
    args = parser.parse_args()

    t = load_truth(args.truth)
    data = Data(t["lists"], t["x"])
    hyper = Hyper()
    OUT.mkdir(parents=True, exist_ok=True)
    gx, gy, grid = plots.grid_points(*t["space"], n=80)
    if args.block in (None, 1):
        block1(t, data, hyper, args)
    if args.block in (None, 2):
        block2(t, data, hyper, args, gx, gy, grid)
    if args.block in (None, 3):
        block3(t, data, hyper, args, gx, gy, grid)
    print("\nfigures in", OUT)


if __name__ == "__main__":
    main()

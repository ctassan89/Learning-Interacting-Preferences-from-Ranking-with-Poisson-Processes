"""Diagnostic plots for the truncated shot-noise Plackett–Luce sampler (label-free quantities only)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

GENRE_COLORS = ["#2A78D6", "#EB6834", "#1BAF7A", "#7F5CC8", "#C0392B"]
CHAIN_COLORS = ["#2A78D6", "#EB6834", "#1BAF7A", "#7F5CC8"]
INK, INK2, HAIR = "#0B0B0B", "#52514E", "#E1E0D9"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.6})


def grid_points(lo, hi, n=80):
    g = np.linspace(lo, hi, n)
    gx, gy = np.meshgrid(g, g)
    return gx, gy, np.column_stack([gx.ravel(), gy.ravel()])


def clean(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, color=HAIR, lw=0.5)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def weight_recovery(ax, true, draws, genre, n_lists, title):
    """Posterior mean and 95% interval of each film's (normalised) weight against its true value."""
    flat = draws.reshape(-1, draws.shape[-1])
    mean, lo, hi = flat.mean(0), *np.quantile(flat, [0.025, 0.975], axis=0)
    for g in np.unique(genre):
        s = genre == g
        ax.errorbar(true[s], mean[s], yerr=[mean[s] - lo[s], hi[s] - mean[s]], fmt="o", ms=3.5, lw=0.6,
                    color=GENRE_COLORS[g], label=f"genre {g + 1}", alpha=0.85)
    never = n_lists == 0
    ax.scatter(true[never], mean[never], s=60, facecolors="none", edgecolors=INK, lw=0.8, label="in no list", zorder=5)
    both = np.concatenate([true, lo[lo > 0], hi])
    lim = (both.min() / 1.5, both.max() * 1.5)
    ax.plot(lim, lim, color=INK2, lw=0.7, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("true value")
    ax.set_ylabel("posterior mean and 95% interval")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    clean(ax)


def eta_map(ax, fig, values, gx, gy, x, tau_true, title, vmax=None):
    """A map of eta (or of normalised eta) with the films and the true mothers."""
    v = values.reshape(gx.shape)
    vmax = v.max() if vmax is None else vmax
    im = ax.imshow(v, origin="lower", extent=(gx.min(), gx.max(), gy.min(), gy.max()), cmap="Blues",
                   norm=matplotlib.colors.PowerNorm(0.4, vmin=0, vmax=vmax))
    ax.scatter(*x.T, s=5, color=INK, alpha=0.5)
    ax.scatter(*tau_true.T, marker="x", s=60, color="#C0392B", lw=1.5)
    fig.colorbar(im, ax=ax, shrink=0.75)
    ax.set_aspect("equal")
    ax.set_title(title, loc="left", fontsize=10, color=INK)


def traces(ax, draws, title, ylabel=""):
    """draws: (chains, iterations)."""
    for c in range(draws.shape[0]):
        ax.plot(draws[c], lw=0.4, alpha=0.6, color=CHAIN_COLORS[c % len(CHAIN_COLORS)], rasterized=True)
    ax.axhline(draws.mean(), color=INK, lw=0.7, ls=(0, (3, 2)))
    ax.set_title(title, loc="left", fontsize=9, color=INK)
    ax.set_xlabel("iteration after burn-in")
    if ylabel:
        ax.set_ylabel(ylabel)
    clean(ax, "y")

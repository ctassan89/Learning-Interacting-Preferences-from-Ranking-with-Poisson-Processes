"""Simulated data with known truth for the truncated shot-noise Plackett–Luce model.

Ideal setting, as suggested at the meeting of 2 December: three well-separated latent genres (mothers) in
[0, 5]^2 with circular kernels and very different popularities, films clustered around them, weights
w_j ~ Gamma(eta(x_j), 1), and N top-m lists drawn from Plackett–Luce(w). Every quantity that enters the
likelihood is fixed by hand or simulated so that we know what the sampler should find
(notes/full_conditionals.pdf, Section 1).

Run from the repository root:

    python -m experiments.sncp.simulate                 # default setting
    python -m experiments.sncp.simulate --users 300     # fewer lists

Writes in results/sncp/simulated/ (or --out):
  truth.npz             everything the sampler should recover, plus the data (positions x, lists)
  checks.png            the four checks to look at BEFORE running the sampler:
                        1 film positions and mothers, 2 the surface eta, 3 the weights on the map,
                        4 share of weight / list places / first places for each genre
and prints the same checks as numbers.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# ---------------------------------------------------------------------------------------- the truth
SPACE = (0.0, 5.0)  # the film space is [0, 5]^2
TAU = np.array([[1.2, 1.2], [3.8, 1.4], [2.5, 3.9]])  # mother locations: three well-separated centres
SIGMA2 = np.array([0.3, 0.3, 0.3]) ** 2  # circular kernels, all of width sigma = 0.3
GAMMA = np.array([30.0, 10.0, 2.0])  # jumps: one popular genre, one medium, one unpopular
FILMS_PER_GENRE = 30  # films placed around each mother
FILM_SPREAD = 0.3  # standard deviation of the films around their mother
MAX_RADIUS = 2.0  # films farther than MAX_RADIUS * FILM_SPREAD from their mother are redrawn: a film outside
#                   every kernel would get eta ~ 0 and a weight ~ 1e-12, which no sampler can recover
N_USERS = 500  # number of top-m lists
M_TOP = 10  # list length
SEED = 2026

GENRE_COLORS = ["#2A78D6", "#EB6834", "#1BAF7A"]
INK, INK2, HAIR = "#0B0B0B", "#52514E", "#E1E0D9"


def gaussian_kernel(x, tau, sigma2):
    """k(x | tau, sigma2 I_d): isotropic Gaussian density, for points x (n, d) and one centre tau (d,)."""
    d = x.shape[1]
    sq = ((x - tau) ** 2).sum(axis=1)
    return np.exp(-sq / (2 * sigma2)) / (2 * np.pi * sigma2) ** (d / 2)


def eta(x, gamma=GAMMA, tau=TAU, sigma2=SIGMA2):
    """Shot-noise intensity eta(x) = sum_l gamma_l k(x | tau_l, sigma2_l)."""
    return sum(g * gaussian_kernel(x, t, s) for g, t, s in zip(gamma, tau, sigma2))


def sample_lists(w, n_users, m, rng):
    """Top-m Plackett–Luce lists by the Gumbel trick: sort log w_j + Gumbel noise, keep the first m."""
    scores = np.log(w)[None, :] + rng.gumbel(size=(n_users, len(w)))
    return np.argsort(-scores, axis=1)[:, :m]


def simulate(n_users=N_USERS, m=M_TOP, films_per_genre=FILMS_PER_GENRE, spread=FILM_SPREAD, seed=SEED,
             tau=TAU, sigma2=SIGMA2, gamma=GAMMA, check_separation=True):
    """Draw films, weights and lists from the truth. The mothers (tau, sigma2, gamma) can be changed to
    build harder settings; check_separation=False allows genres that overlap."""
    rng = np.random.default_rng(seed)
    tau, sigma2, gamma = np.asarray(tau, float), np.asarray(sigma2, float), np.asarray(gamma, float)
    L = len(gamma)

    # sanity check on the truth: kernels and film clouds must not overlap
    if check_separation:
        dist = np.linalg.norm(tau[:, None] - tau[None], axis=-1)[np.triu_indices(L, 1)]
        width = 3 * max(np.sqrt(sigma2).max(), spread)
        assert dist.min() > 2 * width, "mothers too close: genres would overlap"

    # 1. film positions: clustered around the mothers, within MAX_RADIUS * spread of their mother
    genre = np.repeat(np.arange(L), films_per_genre)
    x = tau[genre] + spread * rng.standard_normal((len(genre), 2))
    far = np.linalg.norm(x - tau[genre], axis=1) > MAX_RADIUS * spread
    while far.any():
        x[far] = tau[genre[far]] + spread * rng.standard_normal((far.sum(), 2))
        far = np.linalg.norm(x - tau[genre], axis=1) > MAX_RADIUS * spread
    assert ((x >= SPACE[0]) & (x <= SPACE[1])).all(), "a film fell outside the space"

    # 2. shapes and 3. weights
    eta_x = eta(x, gamma, tau, sigma2)
    w = rng.gamma(eta_x, 1.0)

    # 4. lists
    lists = sample_lists(w, n_users, m, rng)
    return dict(tau=tau, sigma2=sigma2, gamma=gamma, x=x, genre=genre, eta=eta_x, w=w, lists=lists,
                n_users=n_users, m=m, seed=seed, space=np.array(SPACE))


def summary(sim):
    """The checks as numbers: what the sampler should find."""
    genre, w, eta_x, lists = sim["genre"], sim["w"], sim["eta"], sim["lists"]
    L, J = len(sim["gamma"]), len(w)
    counts = np.bincount(lists.ravel(), minlength=J)
    firsts = np.bincount(lists[:, 0], minlength=J)
    rows = []
    for l in range(L):
        g = genre == l
        rows.append(dict(
            genre=l + 1, gamma=sim["gamma"][l], films=int(g.sum()),
            eta_mean=eta_x[g].mean(), w_mean=w[g].mean(),
            weight_share=w[g].sum() / w.sum(),
            place_share=counts[g].sum() / counts.sum(),
            first_share=firsts[g].sum() / firsts.sum(),
            never_listed=int((counts[g] == 0).sum()),
        ))
    print(f"{J} films, {len(lists)} lists of {sim['m']}; {int((counts > 0).sum())} films appear in at least one "
          f"list, the most frequent in {counts.max()} lists")
    print("genre  gamma  films  mean eta  mean w  share of weight  share of places  share of 1st places  never listed")
    for r in rows:
        print(f"{r['genre']:5d}  {r['gamma']:5.0f}  {r['films']:5d}  {r['eta_mean']:8.2f}  {r['w_mean']:6.2f}  "
              f"{r['weight_share']:15.1%}  {r['place_share']:15.1%}  {r['first_share']:19.1%}  {r['never_listed']:12d}")
    return rows, counts


def plot_checks(sim, counts, rows, path):
    x, genre, w, lists = sim["x"], sim["genre"], sim["w"], sim["lists"]
    lo, hi = sim["space"]
    L = len(sim["gamma"])
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    def frame(ax, title):
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_title(title, loc="left", fontsize=10, color=INK)

    # 1. positions and mothers
    ax = axes[0, 0]
    for l in range(L):
        g = genre == l
        ax.scatter(*x[g].T, s=18, color=GENRE_COLORS[l], label=f"genre {l + 1} (γ = {sim['gamma'][l]:g})")
        for r in (1, 2):
            ax.add_patch(plt.Circle(sim["tau"][l], r * np.sqrt(sim["sigma2"][l]), fill=False, ls="--", lw=0.7,
                                    color=GENRE_COLORS[l]))
    ax.scatter(*sim["tau"].T, marker="x", s=90, color=INK, lw=2, label="mothers τ_l")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    frame(ax, "1  Films and mothers (circles: 1σ and 2σ of the kernel)")

    # 2. the surface eta
    ax = axes[0, 1]
    g1 = np.linspace(lo, hi, 250)
    gx, gy = np.meshgrid(g1, g1)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    e = eta(grid, sim["gamma"], sim["tau"], sim["sigma2"]).reshape(gx.shape)
    im = ax.imshow(e, origin="lower", extent=(lo, hi, lo, hi), cmap="Blues",
                   norm=matplotlib.colors.PowerNorm(0.4, vmin=0, vmax=e.max()))  # so the small bump shows too
    cs = ax.contour(gx, gy, e, levels=[1, 5, 20], colors=INK2, linewidths=0.5)
    ax.clabel(cs, fontsize=7, fmt="%g")
    ax.scatter(*x.T, s=6, color=INK, alpha=0.6)
    fig.colorbar(im, ax=ax, shrink=0.8, label="η(x)")
    frame(ax, "2  Shot-noise intensity η(x)")

    # 3. weights on the map
    ax = axes[1, 0]
    sc = ax.scatter(*x.T, c=np.log10(w), s=20 + 60 * w / w.max(), cmap="viridis", edgecolors="none")
    ax.scatter(*x[counts == 0].T, s=40, facecolors="none", edgecolors="#C0392B", lw=0.8, label="in no list")
    fig.colorbar(sc, ax=ax, shrink=0.8, label="log10 w_j")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    frame(ax, "3  Weights w_j ~ Gamma(η(x_j), 1) on the map")

    # 4. what the lists show, by genre
    ax = axes[1, 1]
    keys = [("weight_share", "share of total weight"), ("place_share", "share of list places"),
            ("first_share", "share of first places")]
    width = 0.26
    for k, (key, label) in enumerate(keys):
        vals = [r[key] for r in rows]
        ax.bar(np.arange(L) + (k - 1) * width, vals, width, label=label, color=["#184F95", "#7FA7D9", "#C9D9EE"][k])
    ax.set_xticks(np.arange(L), [f"genre {l + 1}\nγ = {sim['gamma'][l]:g}" for l in range(L)])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(True, axis="y", color=HAIR, lw=0.5)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("4  What the lists show, by genre", loc="left", fontsize=10, color=INK)

    fig.suptitle(f"Simulated data: {len(w)} films, {len(lists)} top-{sim['m']} lists (seed {sim['seed']})",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--users", type=int, default=N_USERS)
    parser.add_argument("--m", type=int, default=M_TOP)
    parser.add_argument("--films-per-genre", type=int, default=FILMS_PER_GENRE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=Path("results/sncp/simulated"))
    args = parser.parse_args()

    sim = simulate(args.users, args.m, args.films_per_genre, seed=args.seed)
    rows, counts = summary(sim)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "truth.npz", **sim)
    plot_checks(sim, counts, rows, args.out / "checks.png")
    print("saved:", args.out / "truth.npz", "and", args.out / "checks.png")


if __name__ == "__main__":
    main()

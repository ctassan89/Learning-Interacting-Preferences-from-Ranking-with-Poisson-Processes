"""Gibbs sampler for the truncated shot-noise Plackett–Luce model (notes/full_conditionals.pdf).

Model: rho_l | w ~ PL(w); w_j | Lambda ~ Gamma(eta(x_j), 1), eta(x) = sum_l gamma_l N_d(x | tau_l, sigma2_l I);
gamma_l ~ Gamma(a0 / L, b0), tau_l ~ N_d(tau0, s0^2 I), sigma2_l ~ IG(a_sigma, b_sigma).

One sweep:
  1. Z | w             waiting times of the race, Z_li ~ Exp(R_li)                          (exact)
  2. mothers | Z       Metropolis–Hastings on log gamma_l, tau_l, log sigma2_l, with w integrated out:
                       p(Lambda | Z) ∝ p(Lambda) prod_j Gamma(eta_j + n_j) / Gamma(eta_j) (1 + E_j)^(-eta_j)
  3. w | Z, mothers    w_j ~ Gamma(eta_j + n_j, 1 + E_j)                                    (exact)
Steps 2 and 3 draw (mothers, w) jointly given Z, so w must be drawn right after the mothers.
Integrating w out in step 2 avoids the strong coupling between w and eta, and the problem of weights
that underflow to 0 when eta_j is tiny.

For testing one block at a time against a simulated truth, run_chain accepts
  fixed_eta   keep the mothers fixed (eta given): only steps 1 and 3 run         (block 1)
  fixed_w     keep the weights fixed: only the mothers run, targeting p(Lambda | w)  (block 2)
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln

TINY = 1e-300  # floor for eta: a Gamma shape must be > 0
TARGET_ACCEPT = 0.3  # MH step sizes are adapted towards this rate during burn-in only


# ------------------------------------------------------------------------------------------- model pieces
@dataclass
class Hyper:
    """Hyperparameters (we calibrate them). Defaults suit the simulated data in [0, 5]^2."""
    a0: float = 2.0  # gamma_l ~ Gamma(a0 / L, b0): small a0 / L switches unneeded mothers off
    b0: float = 0.04  # prior mean of gamma_l = a0 / (L b0)
    tau0: tuple = (2.5, 2.5)  # tau_l ~ N_d(tau0, s0^2 I): centre of the space ...
    s0: float = 2.0  # ... and a spread that covers it
    a_sigma: float = 3.0  # sigma2_l ~ IG(a_sigma, b_sigma): prior mean b / (a - 1) = 0.1,
    b_sigma: float = 0.2  # i.e. a genre about 0.3 wide


def kernel(x, tau, sigma2):
    """N_d(x_j | tau, sigma2 I) for all films: x (J, d), tau (d,), sigma2 scalar -> (J,)."""
    d = x.shape[1]
    sq = ((x - tau) ** 2).sum(axis=1)
    return np.exp(-sq / (2 * sigma2)) / (2 * np.pi * sigma2) ** (d / 2)


def eta_at(points, gamma, tau, sigma2):
    """eta(y) = sum_l gamma_l k(y | tau_l, sigma2_l) at any points (G, d)."""
    return sum(g * kernel(points, t, s) for g, t, s in zip(gamma, tau, sigma2))


class Data:
    """Top-m lists (N, m) as film indices 0..J-1, and film positions x (J, d).

    Shorter lists are padded with -1 at the end (a list restricted to a subset of films is still a
    Plackett–Luce list on that subset, by Luce's axiom)."""

    def __init__(self, lists, x):
        self.lists = np.asarray(lists, dtype=int)
        self.x = np.asarray(x, dtype=float)
        self.N, self.m = self.lists.shape
        self.J, self.d = self.x.shape
        self.mask = self.lists >= 0  # (N, m): True where a film is listed
        assert (np.diff(self.mask.astype(int), axis=1) <= 0).all(), "padding (-1) must be at the end of a list"
        self.safe = np.where(self.mask, self.lists, 0)  # indices usable for gathering
        self.valid = self.lists[self.mask]
        self.n = np.bincount(self.valid, minlength=self.J)  # number of lists containing each film


# ------------------------------------------------------------------------------------------- the three steps
def sample_z(w, data, rng):
    """Step 1. Z_li ~ Exp(R_li), R_li = total weight still in the race; also returns the exposures E_j."""
    chosen = np.where(data.mask, w[data.safe], 0.0)
    before = np.concatenate([np.zeros((data.N, 1)), np.cumsum(chosen[:, :-1], axis=1)], axis=1)
    rates = w.sum() - before
    Z = rng.exponential(1.0 / rates) * data.mask  # no waiting time after the end of a shorter list
    return Z, exposure(Z, data)


def exposure(Z, data):
    """E_j = sum_{l,i} delta_lij Z_li: total Z, minus the waiting times after film j was picked."""
    tail = np.cumsum(Z[:, ::-1], axis=1)[:, ::-1]  # tail[:, i] = sum_{i' >= i} Z
    after = np.concatenate([tail[:, 1:], np.zeros((data.N, 1))], axis=1)
    E = np.full(data.J, Z.sum())
    np.subtract.at(E, data.valid, after[data.mask])
    return E


def sample_log_gamma(shape, rate, rng):
    """log of Gamma(shape, rate) draws, stable for tiny shapes: for a < 1, G U^(1/a) with G ~ Gamma(a + 1)."""
    small = shape < 1
    logw = np.log(rng.gamma(np.where(small, shape + 1, shape))) - np.log(rate)
    logw[small] += np.log(rng.random(small.sum())) / shape[small]
    return logw


def sample_w(eta, data, E, rng):
    """Step 3. w_j ~ Gamma(eta_j + n_j, 1 + E_j). Returns w and log w."""
    logw = sample_log_gamma(eta + data.n, 1.0 + E, rng)
    return np.exp(logw), logw


def loglik_collapsed(data, E):
    """log p(rho, Z | eta) up to a constant, with w integrated out (used in step 2)."""
    log1pE = np.log1p(E)

    def f(eta):
        return float(np.sum(gammaln(eta + data.n) - gammaln(eta) - eta * log1pE))

    return f


def loglik_given_w(logw):
    """log prod_j Gamma(w_j; eta_j, 1) up to a constant (block 2: mothers given known weights)."""

    def f(eta):
        return float(np.sum(eta * logw - gammaln(eta)))

    return f


# ------------------------------------------------------------------------------------------- mothers (step 2)
@dataclass
class Mothers:
    gamma: np.ndarray  # (L,)
    tau: np.ndarray  # (L, d)
    sigma2: np.ndarray  # (L,)
    kern: np.ndarray = field(default=None)  # (L, J) kernels at the films
    eta: np.ndarray = field(default=None)  # (J,)

    def refresh(self, x):
        self.kern = np.stack([kernel(x, t, s) for t, s in zip(self.tau, self.sigma2)])
        self.eta = np.maximum(self.gamma @ self.kern, TINY)

    def copy(self):
        return Mothers(self.gamma.copy(), self.tau.copy(), self.sigma2.copy(), self.kern.copy(), self.eta.copy())


def update_mothers(M, x, loglik, hyper, steps, rng):
    """Step 2. One random-walk MH update of log gamma_l, tau_l and log sigma2_l for each mother.
    steps: (L, 3) proposal scales. Returns (L, 3) acceptance indicators."""
    L = len(M.gamma)
    tau0 = np.asarray(hyper.tau0, dtype=float)
    accepted = np.zeros((L, 3))
    ll = loglik(M.eta)
    for l in range(L):
        # gamma_l: random walk on log gamma; prior Gamma(a0/L, b0) times the Jacobian gives gamma^(a0/L)
        g_old = M.gamma[l]
        g_new = g_old * np.exp(steps[l, 0] * rng.standard_normal())
        eta_new = np.maximum(M.eta + (g_new - g_old) * M.kern[l], TINY)
        ll_new = loglik(eta_new)
        log_r = ll_new - ll + (hyper.a0 / L) * np.log(g_new / g_old) - hyper.b0 * (g_new - g_old)
        if np.log(rng.random()) < log_r:
            M.gamma[l], M.eta, ll = g_new, eta_new, ll_new
            accepted[l, 0] = 1

        # tau_l: Gaussian random walk, symmetric
        t_old = M.tau[l]
        t_new = t_old + steps[l, 1] * rng.standard_normal(t_old.shape)
        k_new = kernel(x, t_new, M.sigma2[l])
        eta_new = np.maximum(M.eta + M.gamma[l] * (k_new - M.kern[l]), TINY)
        ll_new = loglik(eta_new)
        log_r = ll_new - ll - (((t_new - tau0) ** 2).sum() - ((t_old - tau0) ** 2).sum()) / (2 * hyper.s0 ** 2)
        if np.log(rng.random()) < log_r:
            M.tau[l], M.kern[l], M.eta, ll = t_new, k_new, eta_new, ll_new
            accepted[l, 1] = 1

        # sigma2_l: random walk on log sigma2; prior IG(a, b) times the Jacobian gives s^(-a) e^(-b/s)
        s_old = M.sigma2[l]
        s_new = s_old * np.exp(steps[l, 2] * rng.standard_normal())
        k_new = kernel(x, M.tau[l], s_new)
        eta_new = np.maximum(M.eta + M.gamma[l] * (k_new - M.kern[l]), TINY)
        ll_new = loglik(eta_new)
        log_r = ll_new - ll - hyper.a_sigma * np.log(s_new / s_old) - hyper.b_sigma * (1 / s_new - 1 / s_old)
        if np.log(rng.random()) < log_r:
            M.sigma2[l], M.kern[l], M.eta, ll = s_new, k_new, eta_new, ll_new
            accepted[l, 2] = 1
    M.refresh(x)  # recompute eta from scratch: no drift from the incremental updates
    return accepted



# ------------------------------------------------------------------------------------------- initialisation
def kmeans(x, L, rng, iters=50):
    """Plain k-means++ / Lloyd, to place the initial mothers on the films."""
    centres = [x[rng.integers(len(x))]]
    for _ in range(1, L):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centres], axis=0)
        centres.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    centres = np.array(centres)
    for _ in range(iters):
        lab = np.argmin(((x[:, None] - centres[None]) ** 2).sum(-1), axis=1)
        centres = np.array([x[lab == l].mean(0) if (lab == l).any() else centres[l] for l in range(L)])
    return centres


def initial_mothers(data, L, hyper, rng):
    """tau at k-means centres (jittered), sigma2 at its prior mean, gamma so that eta is about 1 at the films."""
    tau = kmeans(data.x, L, rng) + 0.05 * rng.standard_normal((L, data.d))
    sigma2 = np.full(L, hyper.b_sigma / (hyper.a_sigma - 1))
    M = Mothers(np.ones(L), tau, sigma2)
    M.refresh(data.x)
    M.gamma = np.exp(0.5 * rng.standard_normal(L)) / M.kern.sum(0).mean()
    M.refresh(data.x)
    return M


# ------------------------------------------------------------------------------------------- one chain
def run_chain(data, L, hyper, n_iter, burn_in, seed, grid=None, trace_points=None, fixed_eta=None, fixed_w=None,
              mothers=None, adapt_every=50, thin=1, dtype=np.float64):
    """Run one chain and keep the draws after burn-in.

    grid: (G, d) points where the posterior mean of eta is accumulated (a label-free map of the mothers);
          also the mean of the normalised map eta(y) / sum_j eta(x_j), which ignores the scale of w.
    trace_points: (P, d) points where eta and normalised eta are kept at every iteration (for traces, R-hat).
    fixed_eta: (J,) keep eta fixed, run steps 1 and 3 only (block 1).
    fixed_w: (J,) keep w fixed, run the mothers only, targeting p(Lambda | w) (block 2).
    mothers: optional initial Mothers (otherwise initial_mothers).
    thin, dtype: keep every thin-th draw of p, w, eta (and of the mothers and traces) in this dtype, to save
                 memory with many films; the posterior means p_mean, eta_mean use every iteration.
    """
    rng = np.random.default_rng(seed)
    run_mothers = fixed_eta is None
    run_weights = fixed_w is None
    if run_mothers:
        M = mothers.copy() if mothers is not None else initial_mothers(data, L, hyper, rng)
        eta = M.eta
    else:
        eta = np.maximum(np.asarray(fixed_eta, dtype=float), TINY)
    if run_weights:
        w = eta * (data.n + 1) / (data.n + 1).mean()  # start: weights roughly proportional to the counts
        logw = np.log(w)
    else:
        w = np.asarray(fixed_w, dtype=float)
        logw = np.log(w)
    steps = np.tile([0.3, 0.1, 0.3], (L, 1))
    acc_window = np.zeros((L, 3))
    acc_total = np.zeros((L, 3))

    keep = (n_iter - burn_in) // thin
    n_post = keep * thin  # post burn-in iterations that enter the running means
    out = dict(p=np.empty((keep, data.J), dtype), w=np.empty((keep, data.J), dtype),
               eta=np.empty((keep, data.J), dtype), p_mean=np.zeros(data.J), eta_mean=np.zeros(data.J))
    if run_mothers:
        out.update(gamma=np.empty((keep, L)), tau=np.empty((keep, L, data.d)), sigma2=np.empty((keep, L)))
        if grid is not None:
            out["eta_grid_mean"] = np.zeros(len(grid))
            out["eta_grid_norm_mean"] = np.zeros(len(grid))
        if trace_points is not None:
            out["eta_trace"] = np.empty((keep, len(trace_points)))
            out["eta_trace_norm"] = np.empty((keep, len(trace_points)))

    for it in range(n_iter):
        if run_weights:
            Z, E = sample_z(w, data, rng)  # step 1
        if run_mothers:  # step 2
            loglik = loglik_collapsed(data, E) if run_weights else loglik_given_w(logw)
            a = update_mothers(M, data.x, loglik, hyper, steps, rng)
            eta = M.eta
            if it < burn_in:
                acc_window += a
                if (it + 1) % adapt_every == 0:  # adapt step sizes during burn-in only
                    rate = acc_window / adapt_every
                    steps *= np.exp(rate - TARGET_ACCEPT)
                    # a switched-off mother (gamma ~ 0) accepts every move of tau and sigma2: cap its steps
                    steps = np.minimum(steps, [2.0, hyper.s0, 2.0])
                    acc_window[:] = 0
            elif it < burn_in + n_post:
                acc_total += a
        if run_weights:
            w, logw = sample_w(eta, data, E, rng)  # step 3

        if burn_in <= it < burn_in + n_post:
            p = np.exp(logw - logw.max())
            p /= p.sum()
            out["p_mean"] += p / n_post
            out["eta_mean"] += eta / n_post
        if burn_in <= it < burn_in + n_post and (it - burn_in) % thin == thin - 1:
            k = (it - burn_in) // thin
            out["p"][k] = p
            out["w"][k] = w
            out["eta"][k] = eta
            if run_mothers:
                out["gamma"][k], out["tau"][k], out["sigma2"][k] = M.gamma, M.tau, M.sigma2
                total = eta.sum()
                if grid is not None:
                    e = eta_at(grid, M.gamma, M.tau, M.sigma2)
                    out["eta_grid_mean"] += e / keep
                    out["eta_grid_norm_mean"] += e / total / keep
                if trace_points is not None:
                    e = eta_at(trace_points, M.gamma, M.tau, M.sigma2)
                    out["eta_trace"][k], out["eta_trace_norm"][k] = e, e / total
    if run_mothers:
        out["accept"] = acc_total / n_post  # (L, 3): gamma, tau, sigma2
        out["steps"] = steps
    return out


def run_chains(data, L, hyper, n_iter, burn_in, n_chains=4, seed=1234, **kw):
    """Several independent chains (seeds from one SeedSequence); arrays get a leading chain axis."""
    seeds = np.random.SeedSequence(seed).spawn(n_chains)
    chains = [run_chain(data, L, hyper, n_iter, burn_in, s, **kw) for s in seeds]
    return {k: np.stack([c[k] for c in chains]) for k in chains[0]}


# ------------------------------------------------------------------------------------------- diagnostics
def split_rhat(draws):
    """Split R-hat for draws of shape (chains, iterations, ...) -> (...)."""
    c, n = draws.shape[:2]
    half = n // 2
    x = np.concatenate([draws[:, :half], draws[:, half:2 * half]], axis=0)  # (2c, half, ...)
    chain_means = x.mean(1)
    W = x.var(1, ddof=1).mean(0)
    B = half * chain_means.var(0, ddof=1)
    var = (half - 1) / half * W + B / half
    return np.sqrt(var / np.maximum(W, 1e-300))

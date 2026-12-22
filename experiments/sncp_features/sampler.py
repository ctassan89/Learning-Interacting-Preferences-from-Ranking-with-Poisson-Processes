"""Gibbs sampler for the shot-noise Plackett–Luce model in a feature space (new code, the 2-D sampler in
experiments/sncp/sampler.py is untouched).

Model (finite working model of the notes, Section 4, with L mothers and the J catalogue films as atoms):
  rho_l | w ~ PL(w),   w_j | Lambda ~ Gamma(eta_j, 1),   eta_j = sum_l gamma_l K_l(j)
  gamma_l ~ Gamma(a0 / L, b0),  tau_l ~ N_d(0, diag(s^2)),  sigma2_l ~ IG(a_sigma, b_sigma)
  alternative B only: pi_lg ~ Beta(a_pi, b_pi), g = 1..20 (genre profile of mother l)

Kernel of mother l, normalised over the catalogue (a probability on the J films):
  A:  K_l(j) ∝ exp(-|x_j - tau_l|^2 / (2 sigma2_l))
  B:  K_l(j) ∝ exp(-|x_j - tau_l|^2 / (2 sigma2_l)) * prod_g pi_lg^G_jg (1 - pi_lg)^(1 - G_jg)
so sum_j eta_j = sum_l gamma_l exactly, whatever the dimension d: gamma_l is the mass mother l spreads over the
films, and a0 / b0 is the prior expected total mass (the alpha of the base model, which is the limit of one
infinitely wide mother). Normalising over R^d instead would bring a factor (2 pi sigma2)^(-d/2), which in 26
dimensions spans 30 orders of magnitude. A new film at y gets eta(y) = sum_l gamma_l k_l(y) / sum_j k_l(x_j).

One sweep: 1. Z | w (exponential race, exact); 2. each mother | Z by random-walk MH with w integrated out
(log gamma, tau, log sigma2, and for B the 20 logits of pi jointly); 3. w | Z, mothers ~ Gamma(eta + n, 1 + E).
Step sizes adapt during burn-in only.
"""

from dataclasses import dataclass

import numpy as np
from scipy.special import gammaln, logsumexp

from experiments.sncp.sampler import (
    Data,
    exposure,
    kmeans,
    sample_log_gamma,
    sample_z,
    split_rhat,
)  # noqa: F401

TINY = 1e-300
TARGET_ACCEPT = 0.3


@dataclass
class Hyper:
    a0: float = 1.0
    total_mass: float = 300.0  # a0 / b0
    s: np.ndarray = None  # (d,) prior sd of tau per coordinate (default: the data sd)
    a_sigma: float = 4.0
    b_sigma: float = None  # default: set by default_hyper from the spacing of the films
    a_pi: float = 1.0
    b_pi: float = 3.0  # prior mean of pi = 0.25: a film has 2-3 of the 20 genres

    @property
    def b0(self):
        return self.a0 / self.total_mass


def default_hyper(x, k_nn=200, **kw):
    """tau ~ N(0, data sd per coordinate); sigma2 prior mean = median squared distance of a film to its k-th
    nearest film, divided by d (a d-dim Gaussian with variance sigma2 has E|x - tau|^2 = d sigma2): a mother
    covers a few hundred films a priori, as sigma2 = 0.05 did on the 2-D map."""
    rng = np.random.default_rng(0)
    sub = x[rng.choice(len(x), min(2000, len(x)), replace=False)]
    sq = (sub**2).sum(1)[:, None] + (x**2).sum(1)[None, :] - 2 * sub @ x.T
    kth = np.partition(sq, k_nn, axis=1)[:, k_nn]
    m = np.median(kth) / x.shape[1]
    h = Hyper(s=x.std(0), **kw)
    h.b_sigma = h.b_sigma if h.b_sigma is not None else m * (h.a_sigma - 1)
    return h


class FData(Data):
    """Lists and film features: x (J, d) continuous part, G (J, 20) genre indicators for B (or None)."""

    def __init__(self, lists, x, G=None):
        super().__init__(lists, x)
        self.G = None if G is None else np.asarray(G, dtype=float)


class Mothers:
    def __init__(self, gamma, tau, sigma2, logit=None):
        self.gamma, self.tau, self.sigma2, self.logit = gamma, tau, sigma2, logit

    def copy(self):
        return Mothers(
            self.gamma.copy(),
            self.tau.copy(),
            self.sigma2.copy(),
            None if self.logit is None else self.logit.copy(),
        )


def genre_log(G, logit):
    """sum_g G_jg log pi_g + (1 - G_jg) log(1 - pi_g) for logit (20,) -> (J,)."""
    return G @ (-np.logaddexp(0, -logit)) + (1 - G) @ (-np.logaddexp(0, logit))


def log_kernel(data, tau, sigma2, logit=None, sq=None):
    sq = ((data.x - tau) ** 2).sum(1) if sq is None else sq
    lk = -sq / (2 * sigma2)
    if logit is not None:
        lk = lk + genre_log(data.G, logit)
    return lk


def normalised(lk):
    return np.exp(lk - logsumexp(lk))


def eta_new_points(points, M, data, G_points=None):
    """eta at new points y (P, d) (and their genres for B): sum_l gamma_l k_l(y) / sum_j k_l(x_j)."""
    out = np.zeros(len(points))
    for l in range(len(M.gamma)):
        logit = None if M.logit is None else M.logit[l]
        lz = logsumexp(log_kernel(data, M.tau[l], M.sigma2[l], logit))
        lk = -((points - M.tau[l]) ** 2).sum(1) / (2 * M.sigma2[l])
        if logit is not None:
            lk = lk + genre_log(G_points, logit)
        out += M.gamma[l] * np.exp(lk - lz)
    return out


class State:
    """Mothers plus cached per-film quantities: squared distances, normalised kernels, eta."""

    def __init__(self, M, data):
        self.M = M
        L = len(M.gamma)
        self.sq = np.stack([((data.x - M.tau[l]) ** 2).sum(1) for l in range(L)])
        self.gl = (
            None
            if M.logit is None
            else np.stack([genre_log(data.G, M.logit[l]) for l in range(L)])
        )
        self.K = np.stack([normalised(self.lk(l)) for l in range(L)])
        self.eta = np.maximum(M.gamma @ self.K, TINY)

    def lk(self, l, sq=None, sigma2=None, gl=None):
        sq = self.sq[l] if sq is None else sq
        sigma2 = self.M.sigma2[l] if sigma2 is None else sigma2
        out = -sq / (2 * sigma2)
        if self.gl is not None:
            out = out + (self.gl[l] if gl is None else gl)
        return out


def collapsed(data, E):
    """log p(rho, Z | eta) up to a constant, w integrated out."""
    log1pE = np.log1p(E)
    return lambda eta: float(
        np.sum(gammaln(eta + data.n) - gammaln(eta) - eta * log1pE)
    )


def update_mothers(S, data, loglik, h, steps, rng):
    """One MH move per parameter block of each mother. steps (L, 4): gamma, tau, sigma2, pi."""
    M = S.M
    L = len(M.gamma)
    acc = np.zeros((L, 4))
    ll = loglik(S.eta)

    def try_move(l, K_new, log_prior_ratio):
        nonlocal ll
        eta_new = np.maximum(S.eta + M.gamma[l] * (K_new - S.K[l]), TINY)
        ll_new = loglik(eta_new)
        if np.log(rng.random()) < ll_new - ll + log_prior_ratio:
            S.K[l], S.eta, ll = K_new, eta_new, ll_new
            return True
        return False

    for l in range(L):
        g_old = M.gamma[l]  # log gamma random walk; prior Gamma(a0/L, b0) x Jacobian
        g_new = g_old * np.exp(steps[l, 0] * rng.standard_normal())
        eta_new = np.maximum(S.eta + (g_new - g_old) * S.K[l], TINY)
        ll_new = loglik(eta_new)
        if np.log(rng.random()) < ll_new - ll + h.a0 / L * np.log(
            g_new / g_old
        ) - h.b0 * (g_new - g_old):
            M.gamma[l], S.eta, ll = g_new, eta_new, ll_new
            acc[l, 0] = 1

        t_old = M.tau[
            l
        ]  # tau: Gaussian random walk scaled by the prior sd per coordinate
        t_new = t_old + steps[l, 1] * h.s * rng.standard_normal(len(t_old))
        sq_new = ((data.x - t_new) ** 2).sum(1)
        prior = -0.5 * (((t_new / h.s) ** 2).sum() - ((t_old / h.s) ** 2).sum())
        if try_move(l, normalised(S.lk(l, sq=sq_new)), prior):
            M.tau[l], S.sq[l] = t_new, sq_new
            acc[l, 1] = 1

        s_old = M.sigma2[l]  # log sigma2 random walk; prior IG(a, b) x Jacobian
        s_new = s_old * np.exp(steps[l, 2] * rng.standard_normal())
        prior = -h.a_sigma * np.log(s_new / s_old) - h.b_sigma * (1 / s_new - 1 / s_old)
        if try_move(l, normalised(S.lk(l, sigma2=s_new)), prior):
            M.sigma2[l] = s_new
            acc[l, 2] = 1

        if (
            M.logit is not None
        ):  # the 20 logits of pi_l jointly; prior Beta(a, b) x Jacobian = pi^a (1-pi)^b
            q_old = M.logit[l]
            q_new = q_old + steps[l, 3] * rng.standard_normal(len(q_old))
            gl_new = genre_log(data.G, q_new)

            def lp(q):
                return float(
                    np.sum(-h.a_pi * np.logaddexp(0, -q) - h.b_pi * np.logaddexp(0, q))
                )

            if try_move(l, normalised(S.lk(l, gl=gl_new)), lp(q_new) - lp(q_old)):
                M.logit[l], S.gl[l] = q_new, gl_new
                acc[l, 3] = 1
    S.eta = np.maximum(M.gamma @ S.K, TINY)  # from scratch: no drift
    return acc


def initial_mothers(data, L, h, rng):
    """tau at k-means centres (for B on continuous + genres), sigma2 at its prior mean, pi = smoothed genre
    frequencies of the k-means cluster, gamma = total_mass / L with jitter."""
    feats = (
        data.x
        if data.G is None
        else np.concatenate([data.x / data.x.std(), data.G], axis=1)
    )
    centres = kmeans(feats, L, rng)
    lab = np.argmin(((feats[:, None] - centres[None]) ** 2).sum(-1), axis=1)
    tau = np.stack(
        [
            (
                data.x[lab == l].mean(0)
                if (lab == l).any()
                else data.x[rng.integers(data.J)]
            )
            for l in range(L)
        ]
    ) + 0.05 * h.s * rng.standard_normal((L, data.d))
    sigma2 = np.full(L, h.b_sigma / (h.a_sigma - 1))
    logit = None
    if data.G is not None:
        pi = np.stack(
            [
                (data.G[lab == l].sum(0) + h.a_pi)
                / ((lab == l).sum() + h.a_pi + h.b_pi)
                for l in range(L)
            ]
        )
        logit = np.log(pi) - np.log1p(-pi)
    gamma = h.total_mass / L * np.exp(0.5 * rng.standard_normal(L))
    return Mothers(gamma, tau, sigma2, logit)


def run_chain(
    data,
    L,
    h,
    n_iter,
    burn_in,
    seed,
    thin=10,
    adapt_every=50,
    fixed_eta=None,
    mothers=None,
    dtype=np.float32,
):
    """One chain. Keeps every thin-th draw after burn-in of p (normalised w), eta / sum(eta) and the mothers.
    fixed_eta: (J,) run the base model (only steps 1 and 3)."""
    rng = np.random.default_rng(seed)
    run_m = fixed_eta is None
    if run_m:
        M = mothers.copy() if mothers is not None else initial_mothers(data, L, h, rng)
        S = State(M, data)
        eta = S.eta
    else:
        eta = np.maximum(np.asarray(fixed_eta, float), TINY)
    w = eta * (data.n + 1) / (data.n + 1).mean()
    nb = 4 if data.G is not None else 3
    steps = np.tile([0.3, 0.1, 0.3, 0.1], (L, 1))
    win, tot = np.zeros((L, 4)), np.zeros((L, 4))
    keep = (n_iter - burn_in) // thin
    out = dict(
        p=np.empty((keep, data.J), dtype), eta_norm=np.empty((keep, data.J), dtype)
    )
    if run_m:
        out.update(
            gamma=np.empty((keep, L)),
            tau=np.empty((keep, L, data.d)),
            sigma2=np.empty((keep, L)),
        )
        if data.G is not None:
            out["pi"] = np.empty((keep, L, data.G.shape[1]))
    for it in range(n_iter):
        Z, E = sample_z(w, data, rng)
        if run_m:
            a = update_mothers(S, data, collapsed(data, E), h, steps, rng)
            eta = S.eta
            if it < burn_in:
                win += a
                if (it + 1) % adapt_every == 0:
                    steps[:, :nb] *= np.exp(win[:, :nb] / adapt_every - TARGET_ACCEPT)
                    steps = np.minimum(steps, [2.0, 1.0, 2.0, 1.0])
                    win[:] = 0
            else:
                tot += a
        logw = sample_log_gamma(eta + data.n, 1.0 + E, rng)
        w = np.exp(logw)
        if it >= burn_in and (it - burn_in) % thin == thin - 1:
            k = (it - burn_in) // thin
            if k >= keep:
                continue
            p = np.exp(logw - logw.max())
            out["p"][k] = p / p.sum()
            out["eta_norm"][k] = eta / eta.sum()
            if run_m:
                out["gamma"][k], out["tau"][k], out["sigma2"][k] = (
                    S.M.gamma,
                    S.M.tau,
                    S.M.sigma2,
                )
                if data.G is not None:
                    out["pi"][k] = 1 / (1 + np.exp(-S.M.logit))
    if run_m:
        out["accept"] = tot[:, :nb] / max(1, n_iter - burn_in)
    return out

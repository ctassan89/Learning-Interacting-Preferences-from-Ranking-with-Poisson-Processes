"""Fast sampler for alternative B (same model and priors as sampler.py), with moves that mix better.

Two facts make it fast:
  * only the listed films need the likelihood: with n_j = 0 a film enters through its total eta and total w;
  * Gamma(eta + n) / Gamma(eta) = prod_{k < n} (eta + k), so no log-Gamma is needed.
In the catalogue-normalised kernel the constants prod_g (1 - pi_g) cancel: K_l(j) ∝ exp(-|x_j - tau|^2 / (2 s2)
+ G_j . theta), theta = logit(pi). So pi is a TILT of the genres, not the genre shares of the mother: the shares
to report are sum_j K_l(j) G_jg.

Moves on each mother, given Z with w integrated out: random walks on log gamma, tau (jointly, then one random
coordinate), log sigma2, theta (4 random blocks of 5 genres); a jump of (tau, theta) to the neighbourhood of a
random film (independence proposal, its mixture density is computed exactly). Moves on pairs of mothers: transfer
of mass gamma_a + gamma_b = const. Step sizes adapt during burn-in only.
"""

import numba as nb
import numpy as np

A_PI, B_PI = 1.0, 3.0
JUMP_SD, JUMP_K = (
    0.3,
    4.0,
)  # jump proposal: tau ~ N(x_c, (JUMP_SD s)^2), pi_g ~ Beta(1 + K G_cg, 3 + K (1 - G_cg))
N_MOVES = 7  # gamma, tau, tau coordinate, sigma2, theta blocks, jump, transfer


@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


@nb.njit(cache=True, fastmath=True, inline="always")
def _exp(v):
    """exp(v) for v <= 0 as (Taylor of exp(v / 1024))^1024: relative error < 1e-9, and it vectorises."""
    u = max(v, -700.0) / 1024
    e = 1 + u * (
        1
        + u
        / 2
        * (
            1
            + u
            / 3
            * (
                1
                + u
                / 4
                * (
                    1
                    + u
                    / 5
                    * (
                        1
                        + u
                        / 6
                        * (
                            1
                            + u
                            / 7
                            * (
                                1
                                + u
                                / 8
                                * (
                                    1
                                    + u
                                    / 9
                                    * (
                                        1
                                        + u
                                        / 10
                                        * (1 + u / 11 * (1 + u / 12 * (1 + u / 13)))
                                    )
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    e *= e
    e *= e
    e *= e
    e *= e
    e *= e
    e *= e
    e *= e
    e *= e
    e *= e
    e *= e
    return e


@nb.njit(cache=True, fastmath=True)
def _kernel(sq, gl, s2, J1, out):
    """Normalised kernel at the listed films (the first J1) into out; returns log of the normaliser."""
    J, c = len(sq), 1 / (2 * s2)
    m = -1e300
    for j in range(J):
        m = max(m, gl[j] - sq[j] * c)
    tot = 0.0
    for j in range(J1):
        out[j] = _exp(gl[j] - sq[j] * c - m)
        tot += out[j]
    for j in range(J1, J):
        tot += _exp(gl[j] - sq[j] * c - m)
    for j in range(J1):
        out[j] /= tot
    return m + np.log(tot)


@nb.njit(cache=True)
def _ll(eta, mass, n, lE, lT):
    """log p(rho, Z | eta) + const. eta: listed films; mass: total eta; lE, lT: log(1 + E) listed / unlisted."""
    r, s = 0.0, 0.0
    for j in range(len(eta)):
        e = max(eta[j], 1e-300)
        s += e
        r -= e * lE[j]
        q = 1.0
        for k in range(n[j]):
            q *= e + k
            if q > 1e200:
                r += np.log(q)
                q = 1.0
        r += np.log(q)
    return r - max(mass - s, 0.0) * lT


@nb.njit(cache=True)
def _log_softplus_prior(t, a, b):
    """log density (up to a constant) of theta when pi = expit(theta) ~ Beta(a, b)."""
    return -a * np.logaddexp(0.0, -t) - b * np.logaddexp(0.0, t)


@nb.njit(cache=True, fastmath=True)
def _log_jump(tau, th, x, G, s, lb):
    """log q(tau, theta) up to a constant: mixture over the films. lb: log Beta constants for G = 0, 1."""
    J, d = x.shape
    D = G.shape[1]
    base = 0.0
    add = np.empty(D)
    for g in range(D):
        p0 = _log_softplus_prior(th[g], A_PI, B_PI + JUMP_K) - lb[0]
        p1 = _log_softplus_prior(th[g], A_PI + JUMP_K, B_PI) - lb[1]
        base += p0
        add[g] = p1 - p0
    v = np.empty(J)
    m = -1e300
    for j in range(J):
        a = 0.0
        for k in range(d):
            a -= 0.5 * ((tau[k] - x[j, k]) / (JUMP_SD * s[k])) ** 2
        for g in range(D):
            a += G[j, g] * add[g]
        v[j] = a
        if a > m:
            m = a
    t = 0.0
    for j in range(J):
        t += np.exp(v[j] - m)
    return base + m + np.log(t)


@nb.njit(cache=True)
def _loggamma_draw(a):
    if a >= 1:
        return np.log(np.random.gamma(a, 1.0))
    return np.log(np.random.gamma(a + 1, 1.0)) + np.log(np.random.random()) / a


@nb.njit(cache=True)
def _chain(
    seed,
    lists,
    n,
    x,
    G,
    s,
    a0L,
    b0,
    a_s,
    b_s,
    gamma,
    tau,
    s2,
    th,
    iters,
    burn,
    thin,
    lb,
    prior_only,
):
    """Films are ordered with the listed ones first (J1 = len(n)); lists hold these indices, -1 = padding."""
    np.random.seed(seed)
    L, J, d, D, J1, N = len(gamma), len(x), x.shape[1], G.shape[1], len(n), len(lists)
    sq, gl, K = np.empty((L, J)), np.empty((L, J)), np.empty((L, J1))
    lz = np.empty(L)

    xT, GT = x.T.copy(), G.T.copy()

    def sqdist(t, out):
        out[:] = 0.0
        for k in range(d):
            col, c = xT[k], t[k]
            for j in range(J):
                out[j] += (col[j] - c) ** 2

    for l in range(L):
        sqdist(tau[l], sq[l])
        gl[l] = G @ th[l]
        lz[l] = _kernel(sq[l], gl[l], s2[l], J1, K[l])
    steps = np.empty((L, N_MOVES))
    steps[:] = np.array([0.5, 0.1, 0.3, 0.3, 0.3, 1.0, 1.0])
    win, tried = np.zeros((L, N_MOVES)), np.zeros((L, N_MOVES))
    keep = (iters - burn) // thin
    P, H = np.empty((keep, J), np.float32), np.empty((keep, J), np.float32)
    g_d, t_d, s_d, th_d = (
        np.empty((keep, L)),
        np.empty((keep, L, d)),
        np.empty((keep, L)),
        np.empty((keep, L, D)),
    )
    lE, lT = np.zeros(J1), 0.0
    if prior_only:  # test mode: flat likelihood, the moves must return the prior
        n = np.zeros_like(n)
    w = (n + 1.0) / (n + 1.0).mean() * 0.05
    w_rest = 1.0
    Knew, sqn, gln = np.empty(J1), np.empty(J), np.empty(J)
    E = np.empty(J1)
    zrow = np.empty(lists.shape[1])
    for it in range(iters):
        if not prior_only:  # Z | w, then exposures
            W = w.sum() + w_rest
            T = 0.0
            E[:] = 0.0
            for i in range(N):
                R, m = W, 0
                for q in range(lists.shape[1]):
                    if lists[i, q] < 0:
                        break
                    zrow[q] = np.random.exponential(1.0) / R
                    T += zrow[q]
                    R = max(R - w[lists[i, q]], 1e-300)
                    m += 1
                after = 0.0
                for q in range(m - 1, -1, -1):
                    E[lists[i, q]] -= after
                    after += zrow[q]
            for j in range(J1):
                lE[j] = np.log1p(max(T + E[j], 0.0))
            lT = np.log1p(T)
        eta = np.zeros(J1)
        for l in range(L):
            eta += gamma[l] * K[l]
        mass = gamma.sum()
        ll = _ll(eta, mass, n, lE, lT)
        for l in range(L):
            for mv in range(N_MOVES + 3):  # moves 4..7 are the four genre blocks
                kind = mv if mv < 4 else (4 if mv < 8 else mv - 3)
                st = steps[l, kind]
                if (kind == 6 and L == 1) or (kind == 5 and np.random.random() > 1 / L):
                    continue  # the jump is costly and rarely accepted: about one mother per sweep
                tried[l, kind] += 1
                if kind == 0:
                    g2 = gamma[l] * np.exp(st * np.random.normal())
                    en = eta + (g2 - gamma[l]) * K[l]
                    lln = _ll(en, mass + g2 - gamma[l], n, lE, lT)
                    lr = a0L * np.log(g2 / gamma[l]) - b0 * (g2 - gamma[l])
                    if np.log(np.random.random()) < lln - ll + lr:
                        mass += g2 - gamma[l]
                        gamma[l], eta, ll = g2, en, lln
                        win[l, kind] += 1
                    continue
                if (
                    kind == 6
                ):  # transfer: gamma_l + gamma_b fixed, random walk on the logit of the share
                    b = (l + 1 + np.random.randint(L - 1)) % L
                    c = gamma[l] + gamma[b]
                    if gamma[l] <= 0 or gamma[b] <= 0:
                        continue
                    y = np.log(gamma[l]) - np.log(gamma[b]) + st * np.random.normal()
                    ga = c / (1 + np.exp(-y))
                    gb = c / (1 + np.exp(y))
                    if ga <= 0 or gb <= 0:
                        continue
                    en = eta + (ga - gamma[l]) * K[l] + (gb - gamma[b]) * K[b]
                    lln = _ll(en, mass, n, lE, lT)
                    lr = a0L * (
                        np.log(ga) + np.log(gb) - np.log(gamma[l]) - np.log(gamma[b])
                    )
                    if np.log(np.random.random()) < lln - ll + lr:
                        gamma[l], gamma[b], eta, ll = ga, gb, en, lln
                        win[l, kind] += 1
                    continue
                t2, v2, h2 = tau[l].copy(), s2[l], th[l].copy()
                lr = 0.0
                sqn[:] = sq[l]
                gln[:] = gl[l]
                if kind == 1 or kind == 2:
                    if kind == 1:
                        for k in range(d):
                            t2[k] += st * s[k] * np.random.normal()
                    else:
                        k = np.random.randint(d)
                        t2[k] += st * s[k] * np.random.normal()
                    sqdist(t2, sqn)
                elif kind == 3:
                    v2 = s2[l] * np.exp(st * np.random.normal())
                    lr = -a_s * np.log(v2 / s2[l]) - b_s * (1 / v2 - 1 / s2[l])
                elif kind == 4:
                    for g in np.random.permutation(D)[:5]:
                        h2[g] += st * np.random.normal()
                        lr += _log_softplus_prior(
                            h2[g], A_PI, B_PI
                        ) - _log_softplus_prior(th[l, g], A_PI, B_PI)
                        dlt = h2[g] - th[l, g]
                        col = GT[g]
                        for j in range(J):
                            gln[j] += col[j] * dlt
                else:  # jump to a random film
                    c = np.random.randint(J)
                    for k in range(d):
                        t2[k] = x[c, k] + JUMP_SD * s[k] * np.random.normal()
                    for g in range(D):
                        a, b_ = A_PI + JUMP_K * G[c, g], B_PI + JUMP_K * (1 - G[c, g])
                        h2[g] = _loggamma_draw(a) - _loggamma_draw(b_)
                        lr += _log_softplus_prior(
                            h2[g], A_PI, B_PI
                        ) - _log_softplus_prior(th[l, g], A_PI, B_PI)
                    lr += _log_jump(tau[l], th[l], x, G, s, lb) - _log_jump(
                        t2, h2, x, G, s, lb
                    )
                    sqdist(t2, sqn)
                    gln[:] = G @ h2
                for k in range(d):
                    lr -= 0.5 * (t2[k] ** 2 - tau[l, k] ** 2) / s[k] ** 2
                z = _kernel(sqn, gln, v2, J1, Knew)
                en = eta + gamma[l] * (Knew - K[l])
                lln = _ll(en, mass, n, lE, lT)
                if np.log(np.random.random()) < lln - ll + lr:
                    tau[l], s2[l], th[l], sq[l], gl[l], K[l] = (
                        t2,
                        v2,
                        h2,
                        sqn,
                        gln,
                        Knew,
                    )
                    lz[l], eta, ll = z, en, lln
                    win[l, kind] += 1
        if it < burn:
            if (it + 1) % 50 == 0:
                for l in range(L):
                    for k in (0, 1, 2, 3, 4, 6):
                        steps[l, k] = min(
                            steps[l, k] * np.exp(win[l, k] / max(tried[l, k], 1) - 0.3),
                            3.0,
                        )
                win[:] = 0
                tried[:] = 0
        # w | Z, mothers: the listed films, and the total of the others
        eta = np.zeros(J1)
        for l in range(L):
            eta += gamma[l] * K[l]
        rest = max(gamma.sum() - eta.sum(), 1e-300)
        if not prior_only:
            for j in range(J1):
                w[j] = np.exp(_loggamma_draw(max(eta[j], 1e-300) + n[j]) - lE[j])
            w_rest = np.exp(_loggamma_draw(rest) - lT)
        if it >= burn and (it - burn) % thin == thin - 1:
            k = (it - burn) // thin
            if k < keep:
                g_d[k], t_d[k], s_d[k], th_d[k] = gamma, tau, s2, th
                full = np.zeros(J)
                for l in range(L):
                    for j in range(J):
                        full[j] += gamma[l] * np.exp(
                            gl[l, j] - sq[l, j] / (2 * s2[l]) - lz[l]
                        )
                H[k] = full / full.sum()
                # split the unlisted total among the films (Dirichlet, by normalised Gammas in log scale)
                lw = np.empty(J)
                for j in range(J1):
                    lw[j] = np.log(max(w[j], 1e-300))
                m = -1e300
                for j in range(J1, J):
                    lw[j] = _loggamma_draw(max(full[j], 1e-300))
                    m = max(m, lw[j])
                if J > J1:
                    t = np.exp(lw[J1:] - m).sum()
                    lw[J1:] += np.log(max(w_rest, 1e-300)) - m - np.log(t)
                pp = np.exp(lw - lw.max())
                P[k] = pp / pp.sum()
    return P, H, g_d, t_d, s_d, th_d, win.sum(0) / np.maximum(tried.sum(0), 1), steps


def _lbeta():
    from scipy.special import betaln

    return np.array([betaln(A_PI, B_PI + JUMP_K), betaln(A_PI + JUMP_K, B_PI)])


def run_chain_b(
    lists, x, G, L, h, iters, burn, seed, thin=10, init=None, prior_only=False
):
    """One chain; h: sampler.Hyper from default_hyper(x). Returns the same keys as sampler.run_chain."""
    from experiments.sncp_features.sampler import FData, initial_mothers

    J = len(x)
    rng = np.random.default_rng(seed)
    n = np.bincount(lists[lists >= 0], minlength=J)
    order = np.argsort(n == 0, kind="stable")  # listed films first
    rank = np.empty(J, int)
    rank[order] = np.arange(J)
    J1 = int((n > 0).sum())
    M = init if init is not None else initial_mothers(FData(lists, x, G), L, h, rng)
    relabelled = np.where(lists >= 0, rank[np.maximum(lists, 0)], -1)
    P, H, g, t, s2, th, acc, steps = _chain(
        int(rng.integers(2**31)),
        relabelled,
        n[order][:J1].astype(np.int64),
        np.ascontiguousarray(x[order], float),
        np.ascontiguousarray(G[order], float),
        h.s.astype(float),
        h.a0 / L,
        h.b0,
        h.a_sigma,
        h.b_sigma,
        M.gamma.copy(),
        M.tau.copy(),
        M.sigma2.copy(),
        M.logit.copy(),
        iters,
        burn,
        thin,
        _lbeta(),
        prior_only,
    )
    return dict(
        p=P[:, rank],
        eta_norm=H[:, rank],
        gamma=g,
        tau=t,
        sigma2=s2,
        theta=th,
        accept=acc,
        steps=steps,
    )

"""Latent genres of alternative B: match the mothers across draws and chains, and describe the stable ones.

Labels of the mothers are arbitrary, so every draw is matched (Hungarian) to a common set of reference mothers by
the overlap of their contributions c_l(j) = gamma_l K_l(j): overlap(K, K') = sum_j sqrt(K(j) K'(j)) in [0, 1].
The references start from one draw and are re-estimated as the mean kernel of the draws matched to them.

    python -m experiments.sncp_features.latent_genres
Writes results/sncp_features/latent_genres.npz and latent_genres.csv
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from experiments.sncp_features.check import load_space
from experiments.sncp_features.features import CLEAN, CONT, OUT

STEP = 11  # 100 draws per chain
MATCH = 0.7  # a reference mother is "present" in a draw if its best match overlaps at least this much


def kernels(x, G, tau, s2, theta):
    d2 = (x**2).sum(1)[None] - 2 * tau @ x.T + (tau**2).sum(1)[:, None]
    a = -d2 / (2 * s2[:, None]) + theta @ G.T
    a -= a.max(1, keepdims=True)
    K = np.exp(a)
    return K / K.sum(1, keepdims=True)


def main():
    ids, x, G = load_space("B_full_6")
    z = np.load(OUT / "B_full_6_long.npz")
    C, T, L = z["gamma"].shape
    draws = [(c, t) for c in range(C) for t in range(0, T, STEP)]
    gam = np.stack([z["gamma"][c, t] for c, t in draws]).astype(float)
    tau, s2, th = z["tau"], z["sigma2"], z["theta"]
    R = np.stack(
        [
            np.sqrt(
                kernels(
                    x,
                    G,
                    tau[c, t].astype(float),
                    s2[c, t].astype(float),
                    th[c, t].astype(float),
                )
            )
            for c, t in draws
        ]
    ).astype(
        np.float32
    )  # draws x L x J
    chain = np.array([c for c, _ in draws])
    ref = R[len(draws) // C - 1].copy()
    g_ref = gam[len(draws) // C - 1].copy()
    for _ in range(8):
        lab, ov = np.zeros((len(draws), L), int), np.zeros((len(draws), L))
        for i in range(len(draws)):
            O = ref @ R[i].T
            r, c = linear_sum_assignment(-O * np.sqrt(np.outer(g_ref, gam[i])))
            lab[i, r], ov[i, r] = c, O[r, c]
        new = np.zeros_like(ref)
        for l in range(L):
            w = (ov[:, l] >= 0.5) * gam[np.arange(len(draws)), lab[:, l]]
            if w.sum() > 0:
                k = (
                    np.einsum(
                        "i,ij->j",
                        w,
                        R[np.arange(len(draws)), lab[:, l]].astype(float) ** 2,
                    )
                    / w.sum()
                )
                new[l] = np.sqrt(k)
            else:
                new[l] = ref[l]
        g_ref = np.median(gam[np.arange(len(draws))[:, None], lab], axis=0)
        ref = new
    share = gam / gam.sum(1, keepdims=True)
    m_share = share[np.arange(len(draws))[:, None], lab]
    m_s2 = np.stack([s2[c, t][lab[i]] for i, (c, t) in enumerate(draws)])
    present = ov >= MATCH
    clean = pd.read_csv(CLEAN).set_index("movieId").loc[ids]
    f = np.load(OUT / "features.npz")
    X, vocab = f["X"], [str(g) for g in f["genres"]]
    rows = []
    for l in np.argsort(-m_share.mean(0)):
        k = ref[l].astype(float) ** 2
        k /= k.sum()
        prof, cat = k @ G, G.mean(0)
        top = np.argsort(-prof)[:4]
        lift = np.argsort(-prof / (cat + 0.01))[:3]
        rows.append(
            dict(
                mother=l,
                share=m_share[:, l].mean(),
                lo=np.quantile(m_share[:, l], 0.05),
                hi=np.quantile(m_share[:, l], 0.95),
                sigma2=np.median(m_s2[:, l]),
                **{f"present_c{c}": present[chain == c, l].mean() for c in range(C)},
                eff_films=np.exp(-(k * np.log(k + 1e-300)).sum()),
                year=k @ clean.year.to_numpy(),
                runtime=k @ clean.runtime.fillna(clean.runtime.median()).to_numpy(),
                **{f"z_{n}": k @ X[:, i] for i, n in enumerate(CONT)},
                genres=", ".join(f"{vocab[g]} {prof[g]:.0%}" for g in top),
                over=", ".join(f"{vocab[g]} x{prof[g] / cat[g]:.1f}" for g in lift),
                films=" | ".join(clean.title.iloc[np.argsort(-k)[:6]]),
            )
        )
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "latent_genres.csv", index=False)
    np.savez_compressed(
        OUT / "latent_genres.npz",
        kernel=(ref**2).astype(np.float32),
        overlap=ov,
        share=m_share,
        sigma2=m_s2,
        chain=chain,
        movieId=ids,
    )
    pd.set_option(
        "display.width", 250, "display.max_columns", 50, "display.max_colwidth", 200
    )
    print(d.drop(columns=["genres", "over", "films"]).round(2).to_string())
    for r in rows:
        print(
            f"#{r['mother']} {r['share']:.1%} | {r['genres']} | {r['over']} | {r['films']}"
        )
    total = gam.sum(1)
    big = np.sort(share, 1)[:, ::-1]
    print(
        "largest shares (mean):",
        big.mean(0)[:12].round(3),
        "| mothers >1%:",
        (share > 0.01).sum(1).mean(),
        "| total",
        total.mean().round(),
    )
    print("clean columns:", list(clean.columns))


if __name__ == "__main__":
    main()

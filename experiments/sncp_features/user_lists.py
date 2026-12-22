"""How well does B infer the list of a single held-out user? Real lists against the model's popularity ranking,
the ranking by training counts, chance, and lists simulated from the model itself (what a perfect model of a
common popularity could reach).

    python -m experiments.sncp_features.user_lists
Writes results/sncp_features/user_lists.npz
"""

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from experiments.sncp.predictive import lists_matrix
from experiments.sncp_features.features import CLEAN, OUT
from experiments.sncp_features.run_all import split

KS = [10, 50, 100, 500, 1000]


def ranks(score, rng):
    """1 = most popular; ties broken at random."""
    o = np.lexsort((rng.random(len(score)), -score))
    r = np.empty(len(score), int)
    r[o] = np.arange(1, len(score) + 1)
    return r


def summary(R):
    """R: users x 10 ranks, nan where missing."""
    return {
        **{f"in top {k}": np.nanmean(np.nansum(R <= k, 1)) for k in KS},
        "median rank": np.nanmedian(R),
    }


def main():
    z = np.load(OUT / "B_full_6_long.npz")
    ids, p = z["movieId"], z["p_mean"].astype(float)
    p /= p.sum()
    raw, is_test = split()
    lists = lists_matrix(raw, {m: i for i, m in enumerate(ids)})
    train, test = lists[~is_test], lists[is_test]
    J, rng = len(ids), np.random.default_rng(0)
    n = np.bincount(train[train >= 0], minlength=J)
    look = lambda r, t: np.where(t >= 0, r[t], np.nan)
    rm, rc = ranks(p, rng), ranks(n.astype(float), rng)
    Rm, Rc = look(rm, test), look(rc, test)
    sims = np.concatenate(
        [
            look(
                rm,
                np.argsort(-(np.log(p) + rng.gumbel(size=(len(test), J))), 1)[:, :10],
            )
            for _ in range(50)
        ]
    )
    chance = np.concatenate([look(ranks(rng.random(J), rng), test) for _ in range(50)])
    d = pd.DataFrame(
        {
            "model B": summary(Rm),
            "training counts": summary(Rc),
            "chance": summary(chance),
            "lists simulated from B": summary(sims),
        }
    ).T
    print(d.round(2).to_string())
    hits = np.nansum(Rm <= 100, 1)
    hs = np.nansum(sims <= 100, 1)
    print(
        "users by films in the model's top 100, real:",
        np.bincount(hits.astype(int), minlength=11) / len(test),
    )
    print(
        "                                  simulated:",
        (np.bincount(hs.astype(int), minlength=11) / len(hs)).round(3),
    )
    print(
        "films per test list:",
        (test >= 0).sum(1).mean(),
        "| never in training:",
        (n[test[test >= 0]] == 0).mean(),
        "| users",
        len(test),
    )
    tk = []
    for t in test:
        t = t[t >= 0]
        tk.append(kendalltau(np.arange(len(t)), -p[t]).statistic)
    tk = np.array(tk)
    print(
        "order inside the list: Kendall tau mean",
        np.nanmean(tk),
        "+-",
        np.nanstd(tk) / np.sqrt(len(tk)),
    )
    # one user at a time: lists of this user against lists of the others, i.e. personal taste not in the model
    title = pd.read_csv(CLEAN).set_index("movieId").loc[ids].title.to_numpy()
    print(
        "model's top 10:",
        [(title[i], round(p[i] * 100, 2)) for i in np.argsort(-p)[:10]],
    )
    m = np.nanmedian(Rm, 1)
    for q in (0.1, 0.5, 0.9):
        u = np.argsort(m)[int(q * (len(m) - 1))]
        print(
            f"user {u} (median rank {m[u]:.0f}):",
            [(title[i], int(rm[i]), int(n[i])) for i in test[u] if i >= 0],
        )
    np.savez_compressed(
        OUT / "user_lists.npz",
        test=test,
        rank_model=rm,
        rank_counts=rc,
        sims=sims,
        n_train=n,
        p=p,
    )


if __name__ == "__main__":
    main()

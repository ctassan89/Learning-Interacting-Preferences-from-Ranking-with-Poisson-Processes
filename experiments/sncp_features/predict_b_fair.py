"""Same budget as the shuffled spaces of predict_b.py (pairs of 30000-iteration chains), on the real space.

    python -m experiments.sncp_features.predict_b_fair
Writes results/sncp_features/B_full_6_fair.json
"""

import json
import multiprocessing as mp

import numpy as np

from experiments.sncp.predictive import lists_matrix, scores
from experiments.sncp_features.check import load_space
from experiments.sncp_features.converge import _job
from experiments.sncp_features.features import OUT
from experiments.sncp_features.run_all import split


def main(pairs=5, L=20, iters=30000, burn=10000, thin=50):
    ids, x, G = load_space("B_full_6")
    raw, is_test = split()
    lists = lists_matrix(raw, {m: i for i, m in enumerate(ids)})
    train, test = lists[~is_test], lists[is_test]
    n_train, n_test = (
        np.bincount(t[t >= 0], minlength=len(ids)) for t in (train, test)
    )
    jobs = [
        (train, x, G, L, iters, burn, thin, 5000 + c, 1.0) for c in range(2 * pairs)
    ]
    with mp.Pool(8) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    out = [
        scores(
            np.concatenate([r["p"] for r in res[2 * k : 2 * k + 2]]).astype(float),
            test,
            n_train,
            n_test,
        )
        for k in range(pairs)
    ]
    (OUT / "B_full_6_fair.json").write_text(json.dumps(out, indent=1, default=float))
    for s in out:
        print(
            f"log score {s['log_score']:.3f}  new picks {s['log_per_pick_new']:.3f}  AUC new {s['new_film_auc']:.3f}"
        )


if __name__ == "__main__":
    main()

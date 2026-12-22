"""Step 4. Every combination (space x alternative A / B) on the real lists: convergence and prediction.

Same held-out users split as experiments/sncp/predictive.py (80% of the users to fit, 20% to judge). For each
space in results/sncp_features/spaces.csv:
  SNCP on the space                     4 chains  -> scores + split R-hat of p and of normalised eta
  SNCP on 5 shuffled spaces (null)      2 chains each: the rows of the features permuted among the films
and once the base model (alpha = 300, the same prior total mass). Scores as in predictive.py: log score of the
held-out lists, mean log probability of a pick of a new film, AUC on the films in no training list.
A combination "works" if it converges (R-hat of eta < 1.01 at 99% of the films) and beats both the base model
and every shuffled space.

    python -m experiments.sncp_features.run_all                  # everything (hours)
    python -m experiments.sncp_features.run_all --spaces B_full_6 --shuffles 2
Writes results/sncp_features/runs/<space>.json (one per space, so the run can be resumed) and results.csv
"""

import argparse
import ast
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from experiments.sncp.predictive import LISTS, SEED, TEST_FRACTION, lists_matrix, scores
from experiments.sncp_features.check import _chain, load_space
from experiments.sncp_features.features import OUT
from experiments.sncp_features.sampler import split_rhat

RUNS = OUT / "runs"


def split():
    raw = [ast.literal_eval(r) for r in pd.read_csv(LISTS).top_movies]
    rng = np.random.default_rng(SEED)
    is_test = np.zeros(len(raw), bool)
    is_test[
        rng.choice(len(raw), int(round(TEST_FRACTION * len(raw))), replace=False)
    ] = True
    return raw, is_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spaces", nargs="*", default=None)
    ap.add_argument("--shuffles", type=int, default=5)
    ap.add_argument("--iters", type=int, default=6000)
    ap.add_argument("--burn", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    spaces = args.spaces or pd.read_csv(OUT / "spaces.csv").space.tolist()
    raw, is_test = split()

    with mp.get_context().Pool(args.workers) as pool:
        ids, x, G = load_space(spaces[0])
        L = lists_matrix(raw, {m: i for i, m in enumerate(ids)})
        train, test = L[~is_test], L[is_test]
        n_train = np.bincount(train[train >= 0], minlength=len(ids))
        n_test = np.bincount(test[test >= 0], minlength=len(ids))
        base_file = RUNS / "base_alpha300.json"
        if not base_file.exists():
            res = pool.map(
                _chain,
                [
                    (s, train, x, G, 3000, 1000, 300.0)
                    for s in np.random.SeedSequence(99).spawn(2)
                ],
            )
            P = np.concatenate([r["p"] for r in res]).astype(float)
            base_file.write_text(
                json.dumps(
                    dict(
                        model="base model, alpha 300",
                        **scores(P, test, n_train, n_test),
                    )
                )
            )
        print("base:", base_file.read_text(), flush=True)

        for tag in spaces:
            f = RUNS / f"{tag}.json"
            if f.exists():
                print(f"{tag}: done already", flush=True)
                continue
            t0 = time.time()
            ids_s, x, G = load_space(tag)
            assert (ids_s == ids).all()
            jobs = [
                (s, train, x, G, args.iters, args.burn, None)
                for s in np.random.SeedSequence(1234).spawn(4)
            ]
            for k in range(args.shuffles):
                perm = np.random.default_rng(1000 + k).permutation(len(ids))
                jobs += [
                    (
                        s,
                        train,
                        x[perm],
                        None if G is None else G[perm],
                        args.iters,
                        args.burn,
                        None,
                    )
                    for s in np.random.SeedSequence(2000 + k).spawn(2)
                ]
            res = pool.map(_chain, jobs)
            real = res[:4]
            P = np.stack([r["p"] for r in real]).astype(float)
            H = np.stack([r["eta_norm"] for r in real]).astype(float)
            rp, rh = split_rhat(P), split_rhat(H)
            g = np.stack([r["gamma"] for r in real]).mean((0, 1))
            out = dict(
                space=tag,
                **scores(P.reshape(-1, P.shape[-1]), test, n_train, n_test),
                rhat_p_median=float(np.median(rp)),
                rhat_p_99=float(np.quantile(rp, 0.99)),
                rhat_p_max=float(rp.max()),
                rhat_eta_median=float(np.median(rh)),
                rhat_eta_99=float(np.quantile(rh, 0.99)),
                rhat_eta_max=float(rh.max()),
                accept=np.stack([r["accept"] for r in real])
                .mean((0, 1))
                .round(3)
                .tolist(),
                active_mothers=int((g > 0.01 * g.sum()).sum()),
                p_mean=P.reshape(-1, P.shape[-1]).mean(0).tolist(),
                eta_mean=H.reshape(-1, H.shape[-1]).mean(0).tolist(),
            )
            shuf = []
            for k in range(args.shuffles):
                S = np.concatenate([r["p"] for r in res[4 + 2 * k : 6 + 2 * k]]).astype(
                    float
                )
                shuf.append(scores(S, test, n_train, n_test))
            out["shuffled"] = shuf
            out["seconds"] = time.time() - t0
            f.write_text(json.dumps(out))
            print(
                f"{tag}: log score {out['log_score']:.3f} (shuffled {np.mean([s['log_score'] for s in shuf]):.3f}), "
                f"AUC new {out['new_film_auc']:.3f} (shuffled max {max(s['new_film_auc'] for s in shuf):.3f}), "
                f"R-hat eta median {out['rhat_eta_median']:.3f} 99% {out['rhat_eta_99']:.3f}, "
                f"{out['active_mothers']} mothers, {out['seconds']:.0f} s",
                flush=True,
            )

    rows = []
    base = json.loads(base_file.read_text())
    for tag in spaces:
        f = RUNS / f"{tag}.json"
        if not f.exists():
            continue
        o = json.loads(f.read_text())
        sh = pd.DataFrame(o["shuffled"])
        rows.append(
            dict(
                space=tag,
                log_score_gain=o["log_score"] - base["log_score"],
                log_score_gain_shuffled_max=sh.log_score.max() - base["log_score"],
                new_film_auc=o["new_film_auc"],
                new_film_auc_shuffled_max=sh.new_film_auc.max(),
                new_film_auc_shuffled_mean=sh.new_film_auc.mean(),
                per_pick_new=o["log_per_pick_new"],
                spearman_new=o["spearman_new"],
                rhat_eta_median=o["rhat_eta_median"],
                rhat_eta_99=o["rhat_eta_99"],
                rhat_p_99=o["rhat_p_99"],
                active_mothers=o["active_mothers"],
                converges=o["rhat_eta_99"] < 1.01,
                beats_null=(o["log_score"] > sh.log_score.max())
                and (o["new_film_auc"] > sh.new_film_auc.max()),
                beats_base=o["log_score"] > base["log_score"],
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "results.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

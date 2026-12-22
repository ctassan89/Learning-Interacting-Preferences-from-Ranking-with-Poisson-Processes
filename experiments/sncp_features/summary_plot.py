"""Step 5. One figure with every combination: does the space help, and does the sampler converge?

    python -m experiments.sncp_features.summary_plot
Reads results/sncp_features/runs/*.json and spaces.csv; writes results/sncp_features/combinations.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.sncp_features.features import OUT
from experiments.sncp_features.run_all import RUNS

C_A, C_B, C_SHUF = "#D1495B", "#00798C", "#9A9A9A"
OLD_MAP_AUC = 0.559  # SNCP on the 2-D openTSNE map, results/sncp/predictive/scores.csv


def main():
    base = json.loads((RUNS / "base_alpha300.json").read_text())
    spaces = pd.read_csv(OUT / "spaces.csv").set_index("space")
    rows = []
    for tag in spaces.index:
        f = RUNS / f"{tag}.json"
        if not f.exists():
            continue
        o = json.loads(f.read_text())
        sh = pd.DataFrame(o["shuffled"])
        rows.append(
            dict(
                space=tag,
                alt=tag[0],
                auc=o["new_film_auc"],
                auc_lo=sh.new_film_auc.min(),
                auc_hi=sh.new_film_auc.max(),
                gain=o["log_score"] - base["log_score"],
                gain_lo=sh.log_score.min() - base["log_score"],
                gain_hi=sh.log_score.max() - base["log_score"],
                rhat=o["rhat_eta_99"],
                rhat_med=o["rhat_eta_median"],
                pop=spaces.loc[tag, "heldout_pop"],
                mothers=o["active_mothers"],
            )
        )
    d = pd.DataFrame(rows).sort_values("auc").reset_index(drop=True)
    y = np.arange(len(d))
    col = np.where(d.alt == "A", C_A, C_B)
    fig, axes = plt.subplots(1, 4, figsize=(22, 0.32 * len(d) + 3), sharey=False)

    ax = axes[0]
    ax.hlines(
        y,
        d.auc_lo,
        d.auc_hi,
        color=C_SHUF,
        lw=5,
        alpha=0.4,
        label="5 shuffled spaces (min-max)",
    )
    ax.scatter(d.auc, y, c=col, s=40, zorder=3)
    ax.axvline(0.5, color="black", lw=0.8, ls=":")
    ax.axvline(
        OLD_MAP_AUC,
        color="black",
        lw=1,
        ls="--",
        label=f"2-D map of today ({OLD_MAP_AUC})",
    )
    ax.set_yticks(y, d.space, fontsize=8)
    ax.set_xlabel("AUC on films in no training list (0.5 = chance)")
    ax.set_title(
        "A. Does the space spot the new films\nthat will be liked?",
        loc="left",
        fontsize=10,
    )
    ax.legend(fontsize=7, loc="lower right")

    ax = axes[1]
    ax.hlines(y, d.gain_lo, d.gain_hi, color=C_SHUF, lw=5, alpha=0.4)
    ax.scatter(d.gain, y, c=col, s=40, zorder=3)
    ax.axvline(0, color="black", lw=0.8, ls=":")
    ax.set_yticks(y, [""] * len(d))
    ax.set_xlabel("log score per held-out list minus base model")
    ax.set_title(
        "B. How much better than the base model\n(grey: same model, shuffled space)",
        loc="left",
        fontsize=10,
    )

    ax = axes[2]
    ax.scatter(d.rhat, y, c=col, s=40, zorder=3, label="99% of the films")
    ax.scatter(d.rhat_med, y, c=col, s=15, marker="|", zorder=3, label="median")
    ax.axvline(1.01, color="black", lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yticks(y, [""] * len(d))
    ax.set_xlabel("split R-hat of normalised eta (target < 1.01)")
    ax.set_title("C. Does the sampler converge?", loc="left", fontsize=10)
    ax.legend(fontsize=7)

    ax = axes[3]
    ax.scatter(d["pop"], d.auc, c=col, s=40)
    for _, r in d.iterrows():
        ax.annotate(r.space, (r["pop"], r.auc), fontsize=6, alpha=0.7)
    ax.set_xlabel("neighbour popularity score of the space (held-out films)")
    ax.set_ylabel("AUC on new films (SNCP)")
    ax.set_title(
        "D. Does the cheap neighbour metric\npredict what the SNCP gets?",
        loc="left",
        fontsize=10,
    )
    for c, lab in [
        (C_A, "A: genres as coordinates"),
        (C_B, "B: Gaussian x Bernoulli genres"),
    ]:
        ax.scatter([], [], c=c, label=lab)
    ax.legend(fontsize=8)
    fig.suptitle(
        "SNCP in feature spaces: every combination (fit on 537 users, judged on 134 held-out users)",
        x=0.01,
        ha="left",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUT / "combinations.png", dpi=120)
    print("written", OUT / "combinations.png")


if __name__ == "__main__":
    main()

"""AE_W: MSE Autoencoder on the RE-WEIGHTED v2 blocks; outputs results/dimensionality_reduction/AE_W.

Same pipeline and architecture as AE_D (input -> 128 -> 64 -> 32, features fitted on the training movies
only), but the block weights are those of results/weight_search/best_weights.json (scripts/weight_search.py),
chosen so that neighbouring films share genre AND popularity in the users' lists:
    text, language, budget  -> 0 (dropped)
    collection              -> 0.25
    year, runtime           -> own weights (the numeric block is split)
    richness                -> new block: log(1 + number of) keywords, companies, writers, actors,
                               standardised on the training movies, total variance 1, times its weight.
Every other block keeps its v2 weight. The users' lists are never used here.

    python -m experiments.dimensionality_reduction.AE.train_ae_weighted
"""

import json

import numpy as np
import torch

from experiments.dimensionality_reduction import common
from experiments.dimensionality_reduction.common import (
    FEATURE_CONFIGURATIONS,
    HIDDEN_DIM,
    LATENT_DIM,
    PROJECT_ROOT,
    prepare_experiment_data,
    save_experiment_outputs,
    set_seed,
    train_autoencoder,
)
from models.AE import autoencoder

EXPERIMENT = "AE_W"
WEIGHTS_PATH = PROJECT_ROOT / "results" / "weight_search" / "best_weights.json"
NUMERIC = ("year", "runtime", "budget")  # column order of the v2 numeric block
RICHNESS = ("keywords", "companies", "writers", "cast")


def reweight(prepared, weights, movies):
    """Rescale the v2 blocks of every split to the new weights, drop zero-weight blocks, add richness."""
    groups = FEATURE_CONFIGURATIONS["D"]
    old = prepared.block_weights
    starts = np.cumsum([0] + [prepared.block_dimensions[g] for g in groups])
    n_num = len(NUMERIC)
    # a v2 numeric column is standardised, divided by sqrt(3) and multiplied by the block weight
    num_scale = np.array(
        [weights[c] / (old["numeric"] / np.sqrt(n_num)) for c in NUMERIC],
        dtype=np.float32,
    )

    index = {m: i for i, m in enumerate(movies["movieId"])}
    rich_raw = np.column_stack(
        [np.log1p(movies[c].map(len).to_numpy(float)) for c in RICHNESS]
    )
    train_rows = [index[m] for m in prepared.movie_ids["train"]]
    mean, std = rich_raw[train_rows].mean(0), rich_raw[train_rows].std(0)
    rich = (
        (rich_raw - mean)
        / np.where(std > 0, std, 1)
        / np.sqrt(len(RICHNESS))
        * weights["richness"]
    )

    kept_dims, out = {}, {}
    for split, F in prepared.features.items():
        parts = []
        for g, a, b in zip(groups, starts[:-1], starts[1:]):
            if g == "numeric":
                cols = F[:, a:b] * num_scale
                keep = num_scale != 0
                parts.append(cols[:, keep])
                kept_dims.update({c: 1 for c, k in zip(NUMERIC, keep) if k})
            elif weights[g] > 0:
                parts.append(F[:, a:b] * (weights[g] / old[g]))
                kept_dims[g] = int(b - a)
        if weights["richness"] > 0:
            parts.append(rich[[index[m] for m in prepared.movie_ids[split]]])
            kept_dims["richness"] = len(RICHNESS)
        out[split] = np.hstack(parts).astype(np.float32)
    prepared.features = out
    prepared.input_dim = out["train"].shape[1]
    prepared.block_dimensions = kept_dims
    prepared.block_weights = {g: float(weights[g]) for g in kept_dims}
    return prepared


def main():
    set_seed()
    weights = json.loads(WEIGHTS_PATH.read_text())
    groups = FEATURE_CONFIGURATIONS["D"]
    prepared = reweight(
        prepare_experiment_data(groups), weights, common.load_cleaned_movies()
    )
    print(
        f"input dimension {prepared.input_dim}: {prepared.block_dimensions}", flush=True
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = autoencoder(prepared.input_dim, HIDDEN_DIM, LATENT_DIM).to(device)
    history, best_epoch, best_loss = train_autoencoder(
        model, prepared.features["train"], prepared.features["val"], device=device
    )
    print(f"best epoch {best_epoch}, validation MSE {best_loss:.5f}", flush=True)
    save_experiment_outputs(
        model,
        prepared,
        history,
        best_epoch,
        best_loss,
        device=device,
        experiment_name=EXPERIMENT,
        feature_groups=tuple(prepared.block_dimensions),
        results_dir=PROJECT_ROOT / "results" / "dimensionality_reduction" / EXPERIMENT,
    )


if __name__ == "__main__":
    main()

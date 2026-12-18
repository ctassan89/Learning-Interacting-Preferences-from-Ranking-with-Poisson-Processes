"""t-SNE visualizations and neighborhood-preservation evaluation, parallel to UMAP.

Input rows are the same saved embeddings UMAP uses (no extra scaling). t-SNE has
no ``transform()``, so train, validation, and held-out rows are embedded jointly
in one fit; held-out metrics are therefore transductive rather than out-of-sample,
and held-out movies are drawn as crosses in the plots. Grid: perplexity 10, 30, 50
in 2D and 3D, plus 100 and 200 in 2D only, all with early exaggeration 12.
``--metric cosine`` changes the t-SNE input metric (directories get a
``_metric_cosine`` suffix); evaluation metrics stay Euclidean, as for UMAP, so
every configuration is scored against the same reference neighbourhoods.
Outputs mirror ``umap_visualization`` under ``<experiment>/tsne_visualization``;
``comparison.csv`` is merged, so a partial run keeps the rows of earlier runs.

    python -m experiments.dimensionality_reduction.visualize_tsne
    python -m experiments.dimensionality_reduction.visualize_tsne --n-components 2 --evaluate-clusters
    python -m experiments.dimensionality_reduction.visualize_tsne --n-components 2 \
        --perplexity 100 200 --metric cosine
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.manifold import TSNE

from experiments.dimensionality_reduction.projection_common import (
    AE_A_PATH,
    METRIC,
    RANDOM_STATE,
    SPLITS,
    TRUSTWORTHINESS_SAMPLE_SIZE,
    EmbeddingRun,
    ProjectionMethod,
    base_argument_parser,
    display_data,
    evaluate_projection,
    evaluate_projection_clusters,
    prepare_cluster_destination,
    projection_output_complete,
    run_projection_cli,
    run_projection_configuration,
    save_projection_plots,
    write_cluster_files,
    comparison_rows,
    write_rows,
)

__all__ = ["AE_A_PATH", "TsneConfiguration", "configurations", "fit_tsne", "main"]

TSNE_METHOD = ProjectionMethod(name="tsne", display="t-SNE", axis="TSNE")
PERPLEXITIES = (10, 30, 50)  # 2D and 3D
LARGE_PERPLEXITIES = (100, 200)  # 2D only: Barnes-Hut cost grows with perplexity
ALL_PERPLEXITIES = PERPLEXITIES + LARGE_PERPLEXITIES
TSNE_METRICS = ("euclidean", "cosine")
DEFAULT_CLUSTER_PERPLEXITY = 50
COMPARISON_KEY = ("n_components", "perplexity", "early_exaggeration", "metric")
EARLY_EXAGGERATION = 12.0
MAX_ITER = 1000
EXTRA_TRUSTWORTHINESS_K = (15,)
HIGHLIGHT_SPLIT = "heldout"
TRANSDUCTIVE_NOTE = (
    "t-SNE has no transform(): all splits are embedded jointly, so held-out "
    "metrics are transductive, not out-of-sample as for UMAP."
)


@dataclass(frozen=True)
class TsneConfiguration:
    """One reproducible t-SNE hyperparameter setting."""

    n_components: int
    perplexity: float
    early_exaggeration: float = EARLY_EXAGGERATION
    metric: str = METRIC

    @property
    def label(self) -> str:
        """Euclidean labels are unchanged; other metrics add a suffix."""
        suffix = "" if self.metric == METRIC else f"_metric_{self.metric}"
        return (
            f"tsne_{self.n_components}d_perplexity_{self.perplexity:g}_"
            f"exag_{self.early_exaggeration:g}{suffix}"
        )


def configurations(
    n_components: tuple[int, ...] = (2, 3),
    *,
    metric: str = METRIC,
    perplexities: tuple[float, ...] | None = None,
) -> list[TsneConfiguration]:
    """Grid for the requested dimensions; ``perplexities`` filters it.

    Perplexities 100 and 200 exist only in 2D.
    """
    if metric not in TSNE_METRICS:
        raise ValueError(f"Unsupported t-SNE metric: {metric!r}.")
    return [
        TsneConfiguration(dimension, perplexity, metric=metric)
        for dimension in n_components
        for perplexity in (ALL_PERPLEXITIES if dimension == 2 else PERPLEXITIES)
        if perplexities is None or perplexity in perplexities
    ]


def fit_tsne(
    embeddings: dict[str, np.ndarray], configuration: TsneConfiguration
) -> tuple[Any, dict[str, np.ndarray]]:
    """Embed all splits jointly with one t-SNE fit and split the result back."""
    stacked = np.concatenate([embeddings[split] for split in SPLITS])
    if configuration.perplexity >= len(stacked):
        raise ValueError("t-SNE perplexity must be smaller than the number of rows.")
    model = TSNE(
        n_components=configuration.n_components,
        perplexity=configuration.perplexity,
        early_exaggeration=configuration.early_exaggeration,
        init="pca",
        method="barnes_hut",
        learning_rate="auto",
        max_iter=MAX_ITER,
        metric=configuration.metric,
        random_state=RANDOM_STATE,
    )
    projected = model.fit_transform(stacked)
    boundaries = np.cumsum([len(embeddings[split]) for split in SPLITS])[:-1]
    return model, dict(zip(SPLITS, np.split(projected, boundaries), strict=True))


def evaluate_tsne(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    *,
    sample_size: int = TRUSTWORTHINESS_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """UMAP's evaluation metrics plus trustworthiness at k=15."""
    return evaluate_projection(
        run,
        coordinates,
        TSNE_METHOD,
        sample_size=sample_size,
        random_state=random_state,
        extra_trustworthiness_k=EXTRA_TRUSTWORTHINESS_K,
    )


def evaluate_tsne_clusters(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    *,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Evaluate train-fitted K-Means/GMM on 2D t-SNE train and held-out rows."""
    return evaluate_projection_clusters(
        run, coordinates, TSNE_METHOD, random_state=random_state
    )


def write_cluster_evaluation(
    run: EmbeddingRun,
    configuration: TsneConfiguration,
    *,
    force: bool = False,
) -> Path:
    """Write opt-in clustering evaluation without changing visualization files."""
    if configuration.n_components != 2:
        raise ValueError(
            "Cluster evaluation is defined only for 2D t-SNE configurations."
        )
    destination = prepare_cluster_destination(
        run.path, TSNE_METHOD, configuration.label, force=force
    )
    _model, coordinates = fit_tsne(run.embeddings, configuration)
    report, details = evaluate_tsne_clusters(run, coordinates)
    report["note"] = TRANSDUCTIVE_NOTE
    return write_cluster_files(destination, report, details)


def _display_data(
    run: EmbeddingRun, coordinates: dict[str, np.ndarray], splits: tuple[str, ...]
) -> Any:
    return display_data(run, coordinates, splits, TSNE_METHOD.axis)


def _plot_title(configuration: TsneConfiguration, label: str) -> str:
    return (
        f"{label} t-SNE ({configuration.n_components}D; "
        f"perplexity={configuration.perplexity:g}, "
        f"early_exaggeration={configuration.early_exaggeration:g}"
        + ("" if configuration.metric == METRIC else f", metric={configuration.metric}")
        + ")"
    )


def _save_plots(
    data: Any, configuration: TsneConfiguration, destination: Path, label: str
) -> None:
    """Save the interactive plot and, for 2D, the PNG; held-out rows are marked."""
    save_projection_plots(
        data,
        destination,
        method=TSNE_METHOD,
        n_components=configuration.n_components,
        title=_plot_title(configuration, label),
        highlight_split=HIGHLIGHT_SPLIT,
    )


def output_complete(destination: Path, n_components: int) -> bool:
    """Return whether metrics and all plots required by this setting exist."""
    return projection_output_complete(destination, n_components, TSNE_METHOD)


def _describe(configuration: TsneConfiguration, model: Any) -> dict[str, Any]:
    return {
        "n_components": configuration.n_components,
        "perplexity": configuration.perplexity,
        "early_exaggeration": configuration.early_exaggeration,
        "init": "pca",
        "method": "barnes_hut",
        "learning_rate": "auto",
        "max_iter": MAX_ITER,
        "metric": configuration.metric,
        "evaluation_metric": METRIC,
        "random_state": RANDOM_STATE,
        "input_scaling": "none (saved embeddings, as for UMAP)",
        "fit_split": "all",
        "fit_splits": list(SPLITS),
        "transform_splits": [],
        "kl_divergence": float(model.kl_divergence_),
        "n_iter": int(model.n_iter_),
        "note": TRANSDUCTIVE_NOTE,
    }


def run_configuration(
    run: EmbeddingRun,
    configuration: TsneConfiguration,
    *,
    splits: tuple[str, ...] = ("train", HIGHLIGHT_SPLIT),
    force: bool = False,
    output_root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Create one t-SNE setting atomically without changing training artifacts."""
    return run_projection_configuration(
        run,
        configuration,
        TSNE_METHOD,
        project=fit_tsne,
        describe=_describe,
        evaluate=evaluate_tsne,
        prepare_display=_display_data,
        save_plots=_save_plots,
        splits=splits,
        force=force,
        output_root=output_root,
    )


def _comparison_key(row: dict[str, Any]) -> tuple[float, float, float, str]:
    return (
        float(row["n_components"]),
        float(row["perplexity"]),
        float(row["early_exaggeration"]),
        str(row["metric"]),
    )


def write_comparison(
    reports: list[tuple[TsneConfiguration, dict[str, Any]]],
    output_root: Path,
    *,
    filename: str = "comparison.csv",
) -> Path:
    """Merge this invocation's settings into the comparison table.

    Rows of settings not run now are kept as they are (text unchanged); a setting
    run again replaces its row in place; new settings are appended.
    """
    new_rows = comparison_rows(
        [
            (
                {
                    "n_components": config.n_components,
                    "perplexity": config.perplexity,
                    "early_exaggeration": config.early_exaggeration,
                },
                report,
            )
            for config, report in reports
        ],
        TSNE_METHOD,
    )
    destination = output_root / filename
    rows: list[dict[str, Any]] = []
    if destination.is_file():
        with destination.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
    positions = {_comparison_key(row): index for index, row in enumerate(rows)}
    for row in new_rows:
        key = _comparison_key(row)
        if key in positions:
            rows[positions[key]] = row
        else:
            positions[key] = len(rows)
            rows.append(row)
    columns = list(dict.fromkeys(column for row in rows for column in row))
    rows = [{column: row.get(column) for column in columns} for row in rows]
    return write_rows(destination, rows)


def _arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    parser = base_argument_parser(__doc__, default_splits=("train", HIGHLIGHT_SPLIT))
    parser.add_argument(
        "--perplexity",
        type=int,
        nargs="+",
        choices=ALL_PERPLEXITIES,
        help="Restrict the sweep to these perplexities (one value with --evaluate-clusters).",
    )
    parser.add_argument(
        "--early-exaggeration", type=float, choices=(EARLY_EXAGGERATION,)
    )
    parser.add_argument("--metric", choices=TSNE_METRICS, default=METRIC)
    parser.add_argument(
        "--comparison-name",
        default="comparison.csv",
        help="Comparison file inside tsne_visualization (merged, never truncated).",
    )
    return parser.parse_args(arguments)


def _selected_cluster_configuration(args: argparse.Namespace) -> TsneConfiguration:
    """Resolve the one 2D setting evaluated by ``--evaluate-clusters`` (default p=50)."""
    if len(args.n_components) != 1 or args.n_components[0] != 2:
        raise ValueError("--evaluate-clusters requires exactly --n-components 2.")
    if args.perplexity is not None and len(args.perplexity) != 1:
        raise ValueError("--evaluate-clusters accepts a single --perplexity.")
    perplexity = (
        DEFAULT_CLUSTER_PERPLEXITY if args.perplexity is None else args.perplexity[0]
    )
    exaggeration = (
        EARLY_EXAGGERATION
        if args.early_exaggeration is None
        else args.early_exaggeration
    )
    return TsneConfiguration(2, perplexity, exaggeration, args.metric)


def main() -> None:
    args = _arguments()
    if not args.evaluate_clusters and not configurations(
        tuple(args.n_components), metric=args.metric, perplexities=args.perplexity
    ):
        raise SystemExit("failed: no t-SNE configuration matches these arguments.")
    run_projection_cli(
        args,
        TSNE_METHOD,
        configurations=lambda n_components: configurations(
            n_components, metric=args.metric, perplexities=args.perplexity
        ),
        select_cluster_configuration=_selected_cluster_configuration,
        run_configuration=run_configuration,
        write_cluster_evaluation=write_cluster_evaluation,
        write_comparison=lambda reports, root: write_comparison(
            reports, root, filename=args.comparison_name
        ),
        output_complete=output_complete,
    )


if __name__ == "__main__":
    main()

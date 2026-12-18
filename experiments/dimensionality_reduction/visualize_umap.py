"""Train-fitted UMAP visualizations and neighborhood-preservation evaluation.

UMAP is fitted only on selected-run training embeddings. Validation and held-out rows
are transformed with the same fitted mapper, never used during fitting.
Evaluation, plotting, and output helpers are shared with t-SNE in ``projection_common``.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from experiments.dimensionality_reduction.projection_common import (
    AE_A_PATH,
    METRIC,
    RANDOM_STATE,
    TRUSTWORTHINESS_SAMPLE_SIZE,
    EmbeddingRun,
    ProjectionMethod,
    _cluster_metrics,
    base_argument_parser,
    display_data,
    evaluate_projection,
    evaluate_projection_clusters,
    experiment_label,
    prepare_cluster_destination,
    projection_output_complete,
    run_projection_cli,
    run_projection_configuration,
    save_projection_plots,
    write_cluster_files,
    write_comparison_table,
)

__all__ = [
    "AE_A_PATH",
    "UMAP",
    "UmapConfiguration",
    "_cluster_metrics",
    "configurations",
    "evaluate_umap",
    "evaluate_umap_clusters",
    "experiment_label",
    "fit_and_transform_umap",
    "output_complete",
    "run_configuration",
    "write_cluster_evaluation",
    "write_comparison",
]

UMAP = ProjectionMethod(name="umap", display="UMAP", axis="UMAP")


@dataclass(frozen=True)
class UmapConfiguration:
    """One reproducible UMAP hyperparameter setting."""

    n_components: int
    n_neighbors: int
    min_dist: float

    @property
    def label(self) -> str:
        return (
            f"umap_{self.n_components}d_neighbors_{self.n_neighbors}_"
            f"min_dist_{self.min_dist:g}"
        )


HYPERPARAMETERS = ((15, 0.1), (30, 0.1), (100, 0.3))


def configurations(n_components: tuple[int, ...] = (2, 3)) -> list[UmapConfiguration]:
    """Return each requested dimensionality paired with all fixed settings."""
    return [
        UmapConfiguration(dimension, neighbors, min_dist)
        for dimension in n_components
        for neighbors, min_dist in HYPERPARAMETERS
    ]


def fit_and_transform_umap(
    embeddings: dict[str, np.ndarray], configuration: UmapConfiguration
) -> tuple[Any, dict[str, np.ndarray]]:
    """Fit UMAP on training rows only, then transform validation and held-out rows."""
    try:
        import umap
    except ImportError as exc:
        raise ImportError("UMAP requires the umap-learn dependency.") from exc
    mapper = umap.UMAP(
        n_components=configuration.n_components,
        n_neighbors=configuration.n_neighbors,
        min_dist=configuration.min_dist,
        metric=METRIC,
        random_state=RANDOM_STATE,
    )
    coordinates = {"train": mapper.fit_transform(embeddings["train"])}
    for split in ("val", "heldout"):
        coordinates[split] = mapper.transform(embeddings[split])
    return mapper, coordinates


def evaluate_umap(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    *,
    sample_size: int = TRUSTWORTHINESS_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Evaluate structural preservation and genre-neighbor similarity of UMAP."""
    return evaluate_projection(
        run, coordinates, UMAP, sample_size=sample_size, random_state=random_state
    )


def evaluate_umap_clusters(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    *,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Evaluate train-fitted K-Means/GMM on 2D UMAP train and held-out rows."""
    return evaluate_projection_clusters(
        run, coordinates, UMAP, random_state=random_state
    )


def write_cluster_evaluation(
    run: EmbeddingRun,
    configuration: UmapConfiguration,
    *,
    force: bool = False,
) -> Path:
    """Write opt-in clustering evaluation without changing visualization files."""
    if configuration.n_components != 2:
        raise ValueError(
            "Cluster evaluation is defined only for 2D UMAP configurations."
        )
    destination = prepare_cluster_destination(
        run.path, UMAP, configuration.label, force=force
    )
    _mapper, coordinates = fit_and_transform_umap(run.embeddings, configuration)
    report, details = evaluate_umap_clusters(run, coordinates)
    return write_cluster_files(destination, report, details)


def _display_data(
    run: EmbeddingRun, coordinates: dict[str, np.ndarray], splits: tuple[str, ...]
) -> Any:
    return display_data(run, coordinates, splits, UMAP.axis)


def _plot_title(configuration: UmapConfiguration, label: str) -> str:
    return (
        f"{label} UMAP ({configuration.n_components}D; "
        f"n_neighbors={configuration.n_neighbors}, min_dist={configuration.min_dist:g})"
    )


def _save_plots(
    data: Any, configuration: UmapConfiguration, destination: Path, label: str
) -> None:
    """Save required interactive plots and the static 2D view when applicable."""
    save_projection_plots(
        data,
        destination,
        method=UMAP,
        n_components=configuration.n_components,
        title=_plot_title(configuration, label),
    )


def output_complete(destination: Path, n_components: int) -> bool:
    """Return whether metrics and all plots required by this setting exist."""
    return projection_output_complete(destination, n_components, UMAP)


def _describe(configuration: UmapConfiguration, _mapper: Any) -> dict[str, Any]:
    return {
        "n_components": configuration.n_components,
        "n_neighbors": configuration.n_neighbors,
        "min_dist": configuration.min_dist,
        "metric": METRIC,
        "random_state": RANDOM_STATE,
        "fit_split": "train",
        "transform_splits": ["val", "heldout"],
    }


def run_configuration(
    run: EmbeddingRun,
    configuration: UmapConfiguration,
    *,
    splits: tuple[str, ...] = ("train",),
    force: bool = False,
    output_root: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Create one UMAP setting atomically without changing training artifacts."""
    return run_projection_configuration(
        run,
        configuration,
        UMAP,
        project=fit_and_transform_umap,
        describe=_describe,
        evaluate=evaluate_umap,
        prepare_display=_display_data,
        save_plots=_save_plots,
        splits=splits,
        force=force,
        output_root=output_root,
    )


def write_comparison(
    reports: list[tuple[UmapConfiguration, dict[str, Any]],], output_root: Path
) -> Path:
    """Write one flat comparison table for settings completed in this invocation."""
    return write_comparison_table(
        [
            (
                {
                    "n_components": config.n_components,
                    "n_neighbors": config.n_neighbors,
                    "min_dist": config.min_dist,
                },
                report,
            )
            for config, report in reports
        ],
        output_root,
        UMAP,
    )


def _arguments() -> argparse.Namespace:
    parser = base_argument_parser(__doc__)
    parser.add_argument("--n-neighbors", type=int, choices=(15, 30, 100))
    parser.add_argument("--min-dist", type=float, choices=(0.1, 0.3))
    return parser.parse_args()


def _selected_cluster_configuration(args: argparse.Namespace) -> UmapConfiguration:
    """Resolve the one explicit 2D setting allowed by ``--evaluate-clusters``."""
    if len(args.n_components) != 1 or args.n_components[0] != 2:
        raise ValueError("--evaluate-clusters requires exactly --n-components 2.")
    if (args.n_neighbors is None) != (args.min_dist is None):
        raise ValueError("--n-neighbors and --min-dist must be provided together.")
    neighbors = 100 if args.n_neighbors is None else args.n_neighbors
    min_dist = 0.3 if args.min_dist is None else args.min_dist
    configuration = UmapConfiguration(2, neighbors, min_dist)
    if (configuration.n_neighbors, configuration.min_dist) not in HYPERPARAMETERS:
        raise ValueError(
            "Requested UMAP hyperparameters are not a supported configuration."
        )
    return configuration


def main() -> None:
    run_projection_cli(
        _arguments(),
        UMAP,
        configurations=configurations,
        select_cluster_configuration=_selected_cluster_configuration,
        run_configuration=run_configuration,
        write_cluster_evaluation=write_cluster_evaluation,
        write_comparison=write_comparison,
        output_complete=output_complete,
    )


if __name__ == "__main__":
    main()

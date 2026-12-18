"""Shared evaluation, plotting, and output helpers for 2D/3D embedding projections.

``visualize_umap`` and ``visualize_tsne`` differ only in how coordinates are
computed. Everything downstream of the coordinates lives here: neighbourhood
preservation metrics, train-fitted cluster evaluation, genre-coloured plots,
atomic output directories, the comparison table, and the shared command line.
A ``ProjectionMethod`` supplies the names that appear in files and metrics.
"""

import argparse
import csv
import json
import shutil
import tempfile
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.manifold import trustworthiness
from sklearn.mixture import GaussianMixture

from experiments.dimensionality_reduction.postprocess import genre_matrix
from experiments.dimensionality_reduction.visualize_pca import (
    MOVIES_CLEAN_PATH,
    SPLITS,
    EmbeddingRun,
    genre_color_map,
    load_experiment,
    metadata_for_movie_ids,
)
from metrics.metrics import (
    average_neighbor_genre_similarity,
    calinski_harabasz_index,
    davies_bouldin_index,
    genre_purity,
    heldout_neighbor_genre_similarity,
    nearest_neighbors,
    nearest_training_neighbors,
    silhouette_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
AE_A_PATH = PROJECT_ROOT / "results" / "dimensionality_reduction" / "AE_A"
RANDOM_STATE = 42
METRIC = "euclidean"
NEIGHBOR_K = 10
TRUSTWORTHINESS_SAMPLE_SIZE = 2_000
CLUSTER_COUNT = 10
CLUSTER_SILHOUETTE_SAMPLE_SIZE = 2_000
CLUSTER_FILES = (
    "train_test_metrics.json",
    "train_test_metrics.csv",
    "kmeans_cluster_details.csv",
    "gmm_cluster_details.csv",
)


@dataclass(frozen=True)
class ProjectionMethod:
    """Names under which one projection method writes files and metrics."""

    name: str  # file stems, metric keys, output directory: "umap"
    display: str  # titles and descriptions: "UMAP"
    axis: str  # coordinate column prefix: "UMAP" -> UMAP1, UMAP2, UMAP3

    @property
    def output_dirname(self) -> str:
        return f"{self.name}_visualization"


# ----------------------------------------------------------------------------- metrics
def _neighbor_overlap(reference: np.ndarray, projected: np.ndarray, k: int) -> float:
    """Return mean set overlap between k-neighbor lists in two spaces."""
    reference_indices, _ = nearest_neighbors(reference, k=k, metric=METRIC)
    projected_indices, _ = nearest_neighbors(projected, k=k, metric=METRIC)
    return float(
        np.mean(
            [
                len(set(left).intersection(right)) / k
                for left, right in zip(
                    reference_indices, projected_indices, strict=True
                )
            ]
        )
    )


def _heldout_neighbor_overlap(
    reference_train: np.ndarray,
    reference_heldout: np.ndarray,
    projected_train: np.ndarray,
    projected_heldout: np.ndarray,
    k: int,
) -> float:
    """Compare each held-out item's k training neighbours before and after projection."""
    reference_indices, _ = nearest_training_neighbors(
        reference_train, reference_heldout, k=k, metric=METRIC
    )
    projected_indices, _ = nearest_training_neighbors(
        projected_train, projected_heldout, k=k, metric=METRIC
    )
    return float(
        np.mean(
            [
                len(set(left).intersection(right)) / k
                for left, right in zip(
                    reference_indices, projected_indices, strict=True
                )
            ]
        )
    )


def evaluate_projection(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    method: ProjectionMethod,
    *,
    sample_size: int = TRUSTWORTHINESS_SAMPLE_SIZE,
    random_state: int = RANDOM_STATE,
    extra_trustworthiness_k: Iterable[int] = (),
) -> dict[str, Any]:
    """Evaluate structural preservation and genre-neighbor similarity.

    Trustworthiness and train neighbor overlap operate on a fixed random sample
    of training rows. Held-out overlap and held-out genre similarity compare
    each held-out row to the training set in both original and projected spaces.
    ``extra_trustworthiness_k`` adds ``trustworthiness_k<k>`` entries computed on
    the same training sample (k is capped below half the sample, as sklearn needs).
    """
    train = run.embeddings["train"]
    heldout = run.embeddings["heldout"]
    projected_train = coordinates["train"]
    projected_heldout = coordinates["heldout"]
    sample_count = min(sample_size, len(train))
    sample_indices = np.random.default_rng(random_state).choice(
        len(train), size=sample_count, replace=False
    )
    evaluation_k = min(NEIGHBOR_K, sample_count - 1, len(heldout), len(train))
    if evaluation_k < 1:
        raise ValueError(
            "At least two training embeddings and one held-out embedding are required."
        )
    all_ids = np.concatenate([run.movie_ids["train"], run.movie_ids["heldout"]])
    genres = genre_matrix(all_ids)
    train_genres = genres[: len(train)]
    heldout_genres = genres[len(train) :]
    report: dict[str, Any] = {
        "metric": METRIC,
        "random_state": random_state,
        "neighbor_k": evaluation_k,
        "trustworthiness": {
            "value": float(
                trustworthiness(
                    train[sample_indices],
                    projected_train[sample_indices],
                    n_neighbors=evaluation_k,
                    metric=METRIC,
                )
            ),
            "scope": "training sample only",
            "sample_size": sample_count,
        },
    }
    for requested_k in extra_trustworthiness_k:
        k = min(int(requested_k), (sample_count - 1) // 2)
        if k < 1:
            raise ValueError("The training sample is too small for trustworthiness.")
        report[f"trustworthiness_k{requested_k}"] = {
            "value": float(
                trustworthiness(
                    train[sample_indices],
                    projected_train[sample_indices],
                    n_neighbors=k,
                    metric=METRIC,
                )
            ),
            "n_neighbors": k,
            "scope": "training sample only",
            "sample_size": sample_count,
        }
    report.update(
        {
            "neighbor_overlap": {
                "train": {
                    "value": _neighbor_overlap(
                        train[sample_indices],
                        projected_train[sample_indices],
                        evaluation_k,
                    ),
                    "scope": "training sample only",
                    "sample_size": sample_count,
                },
                "heldout_to_train": {
                    "value": _heldout_neighbor_overlap(
                        train, heldout, projected_train, projected_heldout, evaluation_k
                    ),
                    "scope": "all held-out rows queried against all training rows",
                    "sample_size": int(len(heldout)),
                },
            },
            "genre_neighbor_jaccard": {
                "train_original": average_neighbor_genre_similarity(
                    train[sample_indices],
                    train_genres[sample_indices],
                    k=evaluation_k,
                    metric=METRIC,
                ),
                f"train_{method.name}": average_neighbor_genre_similarity(
                    projected_train[sample_indices],
                    train_genres[sample_indices],
                    k=evaluation_k,
                    metric=METRIC,
                ),
                "train_scope": "training sample only",
                "heldout_original": heldout_neighbor_genre_similarity(
                    train,
                    heldout,
                    train_genres,
                    heldout_genres,
                    k=evaluation_k,
                    metric=METRIC,
                ),
                f"heldout_{method.name}": heldout_neighbor_genre_similarity(
                    projected_train,
                    projected_heldout,
                    train_genres,
                    heldout_genres,
                    k=evaluation_k,
                    metric=METRIC,
                ),
                "heldout_scope": "all held-out rows queried against all training rows",
            },
            "interpretation": "Neighborhood preservation measures fidelity to the original embedding geometry; it does not establish improved semantic quality.",
        }
    )
    return report


def _metric_or_reason(metric: Any, *args: Any) -> dict[str, Any]:
    """Return a JSON-safe metric value or its mathematical undefined reason."""
    try:
        return {"value": float(metric(*args)), "reason": None}
    except ValueError as exc:
        return {"value": None, "reason": str(exc)}


def _silhouette_with_fixed_sample(
    coordinates: np.ndarray,
    labels: np.ndarray,
    *,
    sample_size: int,
    random_state: int,
) -> dict[str, Any]:
    """Evaluate silhouette on a reproducible subset without changing labels."""
    count = min(sample_size, len(coordinates))
    indices = np.random.default_rng(random_state).choice(
        len(coordinates), size=count, replace=False
    )
    result = _metric_or_reason(silhouette_score, coordinates[indices], labels[indices])
    result.update({"sample_size": int(count), "random_state": random_state})
    return result


def _cluster_metrics(
    coordinates: np.ndarray,
    labels: np.ndarray,
    genres: np.ndarray,
    *,
    random_state: int,
) -> dict[str, Any]:
    """Score a train-fitted clustering on one split of native projected coordinates."""
    result = {
        "n_observations": int(len(coordinates)),
        "occupied_clusters": int(len(np.unique(labels))),
        "silhouette": _silhouette_with_fixed_sample(
            coordinates,
            labels,
            sample_size=CLUSTER_SILHOUETTE_SAMPLE_SIZE,
            random_state=random_state,
        ),
        "davies_bouldin": _metric_or_reason(davies_bouldin_index, coordinates, labels),
        "calinski_harabasz": _metric_or_reason(
            calinski_harabasz_index, coordinates, labels
        ),
        "genre_purity": _metric_or_reason(genre_purity, labels, genres),
    }
    return result


def _genre_names(movie_ids: np.ndarray) -> list[str]:
    """Return the vocabulary in exactly the order used by ``genre_matrix``."""
    import pandas as pd

    metadata = pd.read_csv(MOVIES_CLEAN_PATH, usecols=["movieId", "genres"])
    by_id = metadata.set_index("movieId")["genres"]
    values = []
    for movie_id in movie_ids:
        labels = (
            [] if pd.isna(by_id.loc[movie_id]) else str(by_id.loc[movie_id]).split("|")
        )
        values.extend(label for label in labels if label)
    return sorted(set(values))


def _cluster_details(
    labels: np.ndarray,
    genres: np.ndarray,
    genre_names: list[str],
    split: str,
    method: str,
) -> list[dict[str, Any]]:
    """Describe occupied clusters while retaining multi-label genre proportions."""
    rows = []
    for cluster_id in sorted(int(value) for value in np.unique(labels)):
        members = genres[labels == cluster_id]
        proportions = members.mean(axis=0)
        dominant_index = int(np.argmax(proportions))
        distribution = {
            genre_names[index]: float(value)
            for index, value in enumerate(proportions)
            if value > 0
        }
        rows.append(
            {
                "method": method,
                "split": split,
                "cluster_id": cluster_id,
                "sample_count": int(len(members)),
                "dominant_genre": genre_names[dominant_index],
                "dominant_genre_proportion": float(proportions[dominant_index]),
                "genre_distribution": json.dumps(distribution, sort_keys=True),
            }
        )
    return rows


def evaluate_projection_clusters(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    method: ProjectionMethod,
    *,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Evaluate train-fitted K-Means/GMM on 2D projected train and held-out rows.

    The validation split is intentionally absent: no clustering, semantic, or
    projection metric below uses it.
    """
    train, heldout = coordinates["train"], coordinates["heldout"]
    if (
        train.ndim != 2
        or heldout.ndim != 2
        or train.shape[1] != 2
        or heldout.shape[1] != 2
    ):
        raise ValueError(
            f"Cluster evaluation requires native two-dimensional {method.display} coordinates."
        )
    if len(train) < CLUSTER_COUNT:
        raise ValueError(
            f"K-Means and GMM require at least {CLUSTER_COUNT} training rows."
        )
    if len(heldout) < 1:
        raise ValueError("At least one held-out row is required for evaluation.")
    movie_ids = np.concatenate([run.movie_ids["train"], run.movie_ids["heldout"]])
    genres = genre_matrix(movie_ids)
    train_genres, heldout_genres = genres[: len(train)], genres[len(train) :]
    genre_names = _genre_names(movie_ids)
    if len(genre_names) != genres.shape[1]:
        raise ValueError(
            "Genre vocabulary is inconsistent with the aligned genre matrix."
        )
    kmeans = KMeans(n_clusters=CLUSTER_COUNT, n_init=10, random_state=random_state).fit(
        train
    )
    gmm = GaussianMixture(n_components=CLUSTER_COUNT, random_state=random_state).fit(
        train
    )
    models = {
        "kmeans": (kmeans, kmeans.labels_, kmeans.predict(heldout)),
        "gmm": (gmm, gmm.predict(train), gmm.predict(heldout)),
    }
    methods: dict[str, Any] = {}
    details: dict[str, list[dict[str, Any]]] = {}
    for name, (_model, train_labels, heldout_labels) in models.items():
        methods[name] = {
            "fit_split": "train",
            "parameters": {
                "n_clusters": CLUSTER_COUNT,
                "random_state": random_state,
                **(
                    {"n_init": 10}
                    if name == "kmeans"
                    else {"n_components": CLUSTER_COUNT}
                ),
            },
            "train": _cluster_metrics(
                train, train_labels, train_genres, random_state=random_state
            ),
            "heldout": _cluster_metrics(
                heldout, heldout_labels, heldout_genres, random_state=random_state
            ),
        }
        details[name] = _cluster_details(
            train_labels, train_genres, genre_names, "train", name
        ) + _cluster_details(
            heldout_labels, heldout_genres, genre_names, "heldout", name
        )
    neighbor_k = min(NEIGHBOR_K, len(train) - 1)
    fidelity = evaluate_projection(run, coordinates, method, random_state=random_state)
    report = {
        "status": "success",
        "coordinate_space": f"native 2D {method.display} coordinates",
        "excluded_split": "validation",
        "projection_fidelity": {
            "training_trustworthiness": fidelity["trustworthiness"],
            "training_neighbor_overlap": fidelity["neighbor_overlap"]["train"],
            "heldout_to_training_neighbor_overlap": fidelity["neighbor_overlap"][
                "heldout_to_train"
            ],
            "interpretation": fidelity["interpretation"],
        },
        "semantic_neighbor_metrics": {
            "metric": METRIC,
            "neighbor_k": neighbor_k,
            "train_to_train_excluding_self": average_neighbor_genre_similarity(
                train, train_genres, k=neighbor_k, metric=METRIC
            ),
            "heldout_to_train": heldout_neighbor_genre_similarity(
                train,
                heldout,
                train_genres,
                heldout_genres,
                k=neighbor_k,
                metric=METRIC,
            ),
        },
        "clustering": methods,
    }
    return report, details


def _metric_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten numeric/null train and held-out metrics for a portable CSV."""
    rows = []
    for method, values in report["clustering"].items():
        for split in ("train", "heldout"):
            metrics = values[split]
            for name in (
                "silhouette",
                "davies_bouldin",
                "calinski_harabasz",
                "genre_purity",
            ):
                entry = metrics[name]
                rows.append(
                    {
                        "category": "clustering",
                        "method": method,
                        "split": split,
                        "metric": name,
                        "value": entry["value"],
                        "reason": entry["reason"],
                        "sample_size": entry.get("sample_size"),
                        "random_state": entry.get("random_state"),
                    }
                )
            rows.append(
                {
                    "category": "clustering",
                    "method": method,
                    "split": split,
                    "metric": "occupied_clusters",
                    "value": metrics["occupied_clusters"],
                    "reason": None,
                    "sample_size": None,
                    "random_state": None,
                }
            )
    semantic = report["semantic_neighbor_metrics"]
    for split, key in (
        ("train", "train_to_train_excluding_self"),
        ("heldout", "heldout_to_train"),
    ):
        rows.append(
            {
                "category": "semantic",
                "method": None,
                "split": split,
                "metric": "genre_jaccard_at_10",
                "value": semantic[key],
                "reason": None,
                "sample_size": None,
                "random_state": None,
            }
        )
    return rows


# ----------------------------------------------------------------------------- outputs
def write_atomically(
    destination: Path, prefix: str, write: Callable[[Path], None]
) -> None:
    """Fill a temporary sibling directory, then swap it into ``destination``."""
    temporary = Path(tempfile.mkdtemp(prefix=prefix, dir=destination.parent))
    try:
        write(temporary)
        if destination.exists():
            shutil.rmtree(destination)
        temporary.replace(destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def prepare_cluster_destination(
    run_path: Path, method: ProjectionMethod, label: str, *, force: bool
) -> Path:
    """Return the ``cluster_evaluation`` directory of one setting, refusing overwrites."""
    destination = run_path / method.output_dirname / label / "cluster_evaluation"
    if destination.exists() and not force:
        raise FileExistsError(
            f"{destination} already exists; use --force to replace it."
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    return destination


def write_cluster_files(
    destination: Path,
    report: dict[str, Any],
    details: dict[str, list[dict[str, Any]]],
) -> Path:
    """Atomically write the cluster-evaluation JSON, CSV, and per-cluster tables."""

    def write(temporary: Path) -> None:
        (temporary / "train_test_metrics.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        with (temporary / "train_test_metrics.csv").open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(_metric_rows(report)[0]))
            writer.writeheader()
            writer.writerows(_metric_rows(report))
        fields = [
            "method",
            "split",
            "cluster_id",
            "sample_count",
            "dominant_genre",
            "dominant_genre_proportion",
            "genre_distribution",
        ]
        for method, rows in details.items():
            with (temporary / f"{method}_cluster_details.csv").open(
                "w", newline=""
            ) as output:
                writer = csv.DictWriter(output, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)

    write_atomically(destination, ".cluster-evaluation-", write)
    return destination


def display_data(
    run: EmbeddingRun,
    coordinates: dict[str, np.ndarray],
    splits: tuple[str, ...],
    axis: str,
) -> Any:
    """Join projected coordinates of the requested splits with title and genres."""
    import pandas as pd

    frames = []
    for split in splits:
        metadata = metadata_for_movie_ids(run.movie_ids[split], MOVIES_CLEAN_PATH)
        values = coordinates[split]
        frame = metadata.assign(
            split=split, **{f"{axis}1": values[:, 0], f"{axis}2": values[:, 1]}
        )
        if values.shape[1] == 3:
            frame = frame.assign(**{f"{axis}3": values[:, 2]})
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def experiment_label(experiment_path: Path) -> str:
    """Return a concise chart label while preserving the baseline's historic name."""
    if experiment_path.name == "AE_A":
        return "AE-A baseline"
    if experiment_path.name == "AE_A_large":
        return "AE-A Large"
    return experiment_path.name.replace("_", " ")


def save_projection_plots(
    data: Any,
    destination: Path,
    *,
    method: ProjectionMethod,
    n_components: int,
    title: str,
    highlight_split: str | None = None,
) -> None:
    """Save the interactive plot, plus the static PNG for 2D settings.

    With ``highlight_split`` the rows of that split are drawn on top as black-edged
    crosses in the PNG and as ``x`` symbols in the HTML.
    """
    try:
        import plotly.express as px
    except ImportError as exc:
        raise ImportError(
            f"Plotly is required for interactive {method.display} visualizations."
        ) from exc
    colors = genre_color_map(MOVIES_CLEAN_PATH)
    x, y, z = (f"{method.axis}{index}" for index in (1, 2, 3))
    hover = {
        "movieId": True,
        "genres": True,
        "split": True,
        x: ":.4f",
        y: ":.4f",
        "primary_genre": False,
    }
    symbols = {} if highlight_split is None else {"symbol_map": {highlight_split: "x"}}
    stem = f"{method.name}_{n_components}d"
    if n_components == 2:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(10, 8))
        base = data
        if highlight_split is not None:
            base = data[data["split"] != highlight_split]
        for genre in sorted(data["primary_genre"].unique()):
            subset = base[base["primary_genre"] == genre]
            axis.scatter(
                subset[x],
                subset[y],
                s=12,
                alpha=0.7,
                color=colors[genre],
                label=genre,
                linewidths=0,
            )
        axis.set(xlabel=x, ylabel=y, title=title)
        if highlight_split is not None:
            from matplotlib.lines import Line2D

            highlighted = data[data["split"] == highlight_split]
            axis.scatter(
                highlighted[x],
                highlighted[y],
                s=30,
                marker="X",
                c=[colors[genre] for genre in highlighted["primary_genre"]],
                edgecolors="black",
                linewidths=0.5,
            )
            handles, labels = axis.get_legend_handles_labels()
            handles.append(
                Line2D(
                    [],
                    [],
                    marker="X",
                    linestyle="",
                    markerfacecolor="white",
                    markeredgecolor="black",
                    markersize=8,
                )
            )
            labels.append(f"{highlight_split} (cross)")
            axis.legend(
                handles,
                labels,
                title="Primary genre",
                bbox_to_anchor=(1.02, 1),
                loc="upper left",
            )
        else:
            axis.legend(
                title="Primary genre", bbox_to_anchor=(1.02, 1), loc="upper left"
            )
        figure.savefig(destination / f"{stem}.png", dpi=180, bbox_inches="tight")
        plt.close(figure)
        chart = px.scatter(
            data,
            x=x,
            y=y,
            color="primary_genre",
            symbol="split",
            color_discrete_map=colors,
            hover_name="title",
            hover_data=hover,
            title=title,
            **symbols,
        )
        chart.write_html(
            destination / f"{stem}.html", include_plotlyjs="cdn", full_html=True
        )
    else:
        hover[z] = ":.4f"
        chart = px.scatter_3d(
            data,
            x=x,
            y=y,
            z=z,
            color="primary_genre",
            symbol="split",
            color_discrete_map=colors,
            hover_name="title",
            hover_data=hover,
            title=title,
            **symbols,
        )
        chart.update_traces(marker={"size": 3, "opacity": 0.75})
        chart.write_html(
            destination / f"{stem}.html", include_plotlyjs="cdn", full_html=True
        )


def run_projection_configuration(
    run: EmbeddingRun,
    configuration: Any,
    method: ProjectionMethod,
    *,
    project: Callable[[dict[str, np.ndarray], Any], tuple[Any, dict[str, np.ndarray]]],
    describe: Callable[[Any, Any], dict[str, Any]],
    evaluate: Callable[[EmbeddingRun, dict[str, np.ndarray]], dict[str, Any]],
    prepare_display: Callable[..., Any],
    save_plots: Callable[[Any, Any, Path, str], None],
    splits: tuple[str, ...],
    force: bool,
    output_root: Path | None,
) -> tuple[Path, dict[str, Any]]:
    """Create one projection setting atomically without changing training artifacts.

    ``project`` returns (fitted model, coordinates per split); ``describe`` turns
    the configuration and fitted model into the ``configuration`` metrics block.
    """
    output_root = output_root or run.path / method.output_dirname
    destination = output_root / configuration.label
    if destination.exists() and not force:
        raise FileExistsError(
            f"{destination} already exists; use --force to replace it."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    model, coordinates = project(run.embeddings, configuration)
    report = {
        "configuration": describe(configuration, model),
        "evaluation": evaluate(run, coordinates),
    }
    data = prepare_display(run, coordinates, splits)

    def write(temporary: Path) -> None:
        save_plots(data, configuration, temporary, experiment_label(run.path))
        (temporary / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    write_atomically(destination, f".{configuration.label}-", write)
    return destination, report


def projection_output_complete(
    destination: Path, n_components: int, method: ProjectionMethod
) -> bool:
    """Return whether metrics and all plots required by this setting exist."""
    stem = f"{method.name}_{n_components}d"
    files = {"metrics.json", f"{stem}.png", f"{stem}.html"}
    if n_components == 3:
        files = {"metrics.json", f"{stem}.html"}
    return all((destination / name).is_file() for name in files)


def comparison_rows(
    reports: list[tuple[dict[str, Any], dict[str, Any]]],
    method: ProjectionMethod,
) -> list[dict[str, Any]]:
    """Flatten (hyperparameter columns, metrics report) pairs into comparison rows.

    The ``metric`` column is the projection's own metric when the report records
    one. Extra ``trustworthiness_k<k>`` metrics become trailing columns.
    """
    rows = []
    for hyperparameters, report in reports:
        metrics = report["evaluation"]
        jaccard = metrics["genre_neighbor_jaccard"]
        row = {
            **hyperparameters,
            "metric": report.get("configuration", {}).get("metric", METRIC),
            "random_state": RANDOM_STATE,
            "trustworthiness_train_sample": metrics["trustworthiness"]["value"],
            "trustworthiness_sample_size": metrics["trustworthiness"]["sample_size"],
            "neighbor_overlap_train_sample": metrics["neighbor_overlap"]["train"][
                "value"
            ],
            "neighbor_overlap_heldout_to_train": metrics["neighbor_overlap"][
                "heldout_to_train"
            ]["value"],
            "genre_jaccard_train_original": jaccard["train_original"],
            f"genre_jaccard_train_{method.name}": jaccard[f"train_{method.name}"],
            "genre_jaccard_heldout_original": jaccard["heldout_original"],
            f"genre_jaccard_heldout_{method.name}": jaccard[f"heldout_{method.name}"],
        }
        for key, value in metrics.items():
            if key.startswith("trustworthiness_k"):
                row[f"{key}_train_sample"] = value["value"]
        rows.append(row)
    return rows


def write_rows(destination: Path, rows: list[dict[str, Any]]) -> Path:
    """Write rows as CSV with the first row's columns (or a stub header)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=list(rows[0]) if rows else ["n_components"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return destination


def write_comparison_table(
    reports: list[tuple[dict[str, Any], dict[str, Any]]],
    output_root: Path,
    method: ProjectionMethod,
) -> Path:
    """Write one flat comparison table for settings completed in this invocation."""
    return write_rows(output_root / "comparison.csv", comparison_rows(reports, method))


# ----------------------------------------------------------------------------- command line
def base_argument_parser(
    description: str | None, *, default_splits: tuple[str, ...] = ("train",)
) -> argparse.ArgumentParser:
    """Arguments shared by every projection script; callers add hyperparameters."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--all", action="store_true", help="Run all six configurations."
    )
    parser.add_argument(
        "--n-components", type=int, nargs="+", choices=(2, 3), default=(2, 3)
    )
    parser.add_argument(
        "--experiment",
        type=Path,
        default=AE_A_PATH,
        help="Embedding experiment directory (default: results/dimensionality_reduction/AE_A).",
    )
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=default_splits)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--evaluate-clusters",
        action="store_true",
        help="Opt in to train-fitted clustering/semantic evaluation for one 2D setting.",
    )
    return parser


def run_projection_cli(
    args: argparse.Namespace,
    method: ProjectionMethod,
    *,
    configurations: Callable[[tuple[int, ...]], list[Any]],
    select_cluster_configuration: Callable[[argparse.Namespace], Any],
    run_configuration: Callable[..., tuple[Path, dict[str, Any]]],
    write_cluster_evaluation: Callable[..., Path],
    write_comparison: Callable[[list[tuple[Any, dict[str, Any]]], Path], Path],
    output_complete: Callable[[Path, int], bool],
) -> None:
    """Shared ``main``: either one cluster evaluation or the configuration sweep."""
    experiment_path = args.experiment.resolve()
    output_root = experiment_path / method.output_dirname
    if args.evaluate_clusters:
        try:
            configuration = select_cluster_configuration(args)
            destination = output_root / configuration.label / "cluster_evaluation"
            if args.dry_run:
                print(f"would evaluate: {destination}")
                return
            if args.skip_completed and all(
                (destination / name).is_file() for name in CLUSTER_FILES
            ):
                print(f"skipped: {destination}")
                return
            run = load_experiment(experiment_path)
            write_cluster_evaluation(run, configuration, force=args.force)
            print(f"success: {destination}")
            return
        except Exception as exc:
            raise SystemExit(f"failed: {exc}") from exc
    selected = configurations(tuple(args.n_components))
    if args.dry_run:
        for configuration in selected:
            print(f"would run: {output_root / configuration.label}")
        return
    try:
        run = load_experiment(experiment_path)
        reports = []
        for configuration in selected:
            destination = output_root / configuration.label
            if args.skip_completed and output_complete(
                destination, configuration.n_components
            ):
                print(f"skipped: {destination}")
                continue
            _, report = run_configuration(
                run,
                configuration,
                splits=tuple(args.splits),
                force=args.force,
                output_root=output_root,
            )
            reports.append((configuration, report))
            print(f"success: {destination}")
        if reports:
            write_comparison(reports, output_root)
    except Exception as exc:
        raise SystemExit(f"failed: {exc}") from exc

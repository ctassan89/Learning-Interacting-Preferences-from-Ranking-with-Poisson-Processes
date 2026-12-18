"""Synthetic tests for jointly fitted AE_A t-SNE visualizations."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments.dimensionality_reduction.visualize_pca import EmbeddingRun
from experiments.dimensionality_reduction.visualize_tsne import (
    AE_A_PATH,
    TsneConfiguration,
    _arguments,
    _describe,
    _display_data,
    _save_plots,
    _selected_cluster_configuration,
    configurations,
    evaluate_tsne,
    fit_tsne,
    output_complete,
    run_configuration,
    write_cluster_evaluation,
    write_comparison,
)

MODULE = "experiments.dimensionality_reduction.visualize_tsne"
COMMON = "experiments.dimensionality_reduction.projection_common"


def synthetic_run(dimensions: int = 4) -> EmbeddingRun:
    generator = np.random.default_rng(42)
    embeddings = {
        "train": generator.normal(size=(24, dimensions)),
        "val": generator.normal(size=(6, dimensions)),
        "heldout": generator.normal(size=(8, dimensions)),
    }
    movie_ids = {
        "train": np.arange(1, 25),
        "val": np.arange(25, 31),
        "heldout": np.arange(31, 39),
    }
    return EmbeddingRun(Path("synthetic"), embeddings, movie_ids)


class FakeTsne:
    """Minimal t-SNE double used to assert which rows are passed to fitting."""

    instances = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.fit_rows = None
        self.kl_divergence_ = 0.25
        self.n_iter_ = 999
        type(self).instances.append(self)

    def fit_transform(self, values):
        self.fit_rows = values.copy()
        return values[:, : self.kwargs["n_components"]]


class VisualizeTsneTests(unittest.TestCase):
    def test_configuration_table_has_all_dimensions_and_perplexities(self):
        selected = configurations()
        self.assertEqual(len(selected), 8)
        self.assertEqual({item.n_components for item in selected}, {2, 3})
        self.assertEqual(
            {item.perplexity for item in selected if item.n_components == 2},
            {10, 30, 50, 100, 200},
        )
        self.assertEqual(
            {item.perplexity for item in selected if item.n_components == 3},
            {10, 30, 50},
        )
        self.assertEqual({item.early_exaggeration for item in selected}, {12.0})
        self.assertEqual({item.metric for item in selected}, {"euclidean"})
        self.assertEqual(
            TsneConfiguration(2, 50).label, "tsne_2d_perplexity_50_exag_12"
        )
        self.assertEqual(
            TsneConfiguration(3, 10).label, "tsne_3d_perplexity_10_exag_12"
        )

    def test_metric_and_perplexity_filter_and_labels(self):
        selected = configurations((2, 3), metric="cosine", perplexities=(100, 200))
        self.assertEqual(
            [(c.n_components, c.perplexity, c.metric) for c in selected],
            [(2, 100, "cosine"), (2, 200, "cosine")],
        )
        self.assertEqual(
            selected[0].label, "tsne_2d_perplexity_100_exag_12_metric_cosine"
        )
        self.assertEqual(
            TsneConfiguration(2, 200).label, "tsne_2d_perplexity_200_exag_12"
        )
        self.assertEqual(configurations((3,), perplexities=(100,)), [])
        with self.assertRaises(ValueError):
            configurations(metric="manhattan")

    def test_cosine_metric_is_passed_to_tsne_and_recorded(self):
        run = synthetic_run()
        with patch(f"{MODULE}.TSNE", FakeTsne):
            model, _ = fit_tsne(
                run.embeddings, TsneConfiguration(2, 10, metric="cosine")
            )
        self.assertEqual(model.kwargs["metric"], "cosine")
        described = _describe(TsneConfiguration(2, 10, metric="cosine"), model)
        self.assertEqual(described["metric"], "cosine")
        self.assertEqual(described["evaluation_metric"], "euclidean")

    def test_tsne_is_fit_once_on_all_splits_and_split_back_in_order(self):
        run = synthetic_run()
        FakeTsne.instances = []
        with patch(f"{MODULE}.TSNE", FakeTsne):
            model, coordinates = fit_tsne(run.embeddings, TsneConfiguration(2, 10))
        self.assertEqual(len(FakeTsne.instances), 1)
        np.testing.assert_array_equal(
            model.fit_rows,
            np.concatenate(
                [run.embeddings[split] for split in ("train", "val", "heldout")]
            ),
        )
        for split in ("train", "val", "heldout"):
            np.testing.assert_array_equal(
                coordinates[split], run.embeddings[split][:, :2]
            )
        self.assertEqual(model.kwargs["init"], "pca")
        self.assertEqual(model.kwargs["method"], "barnes_hut")
        self.assertEqual(model.kwargs["early_exaggeration"], 12.0)
        self.assertEqual(model.kwargs["random_state"], 42)
        self.assertEqual(model.kwargs["metric"], "euclidean")

    def test_real_tsne_is_reproducible_on_small_data(self):
        run = synthetic_run()
        config = TsneConfiguration(2, 10)
        _, first = fit_tsne(run.embeddings, config)
        _, second = fit_tsne(run.embeddings, config)
        self.assertEqual(first["train"].shape, (24, 2))
        self.assertEqual(first["val"].shape, (6, 2))
        self.assertEqual(first["heldout"].shape, (8, 2))
        for split in first:
            self.assertTrue(np.isfinite(first[split]).all())
            np.testing.assert_allclose(first[split], second[split])

    def test_perplexity_must_be_smaller_than_row_count(self):
        run = synthetic_run()
        with self.assertRaises(ValueError):
            fit_tsne(run.embeddings, TsneConfiguration(2, 50))

    def test_evaluation_adds_capped_trustworthiness_at_15(self):
        run = synthetic_run()
        genres = np.tile([[1, 0], [0, 1]], (16, 1))
        with patch(f"{COMMON}.genre_matrix", return_value=genres):
            report = evaluate_tsne(run, run.embeddings, sample_size=20)
        self.assertAlmostEqual(report["trustworthiness"]["value"], 1.0)
        self.assertAlmostEqual(report["trustworthiness_k15"]["value"], 1.0)
        # sklearn needs k < n/2: with a 20-row sample k=15 is capped to 9.
        self.assertEqual(report["trustworthiness_k15"]["n_neighbors"], 9)
        self.assertAlmostEqual(report["neighbor_overlap"]["train"]["value"], 1.0)
        self.assertIn("train_tsne", report["genre_neighbor_jaccard"])
        self.assertIn("heldout_tsne", report["genre_neighbor_jaccard"])
        self.assertNotIn("train_umap", report["genre_neighbor_jaccard"])

    def test_display_columns_use_tsne_axis_names(self):
        run = synthetic_run(dimensions=3)
        with TemporaryDirectory() as directory:
            metadata = Path(directory) / "movies.csv"
            metadata.write_text(
                "movieId,title,genres\n2,Second,Drama|Comedy\n1,First,Action\n"
            )
            small = EmbeddingRun(
                Path(directory),
                {
                    "train": run.embeddings["train"][:2],
                    "val": run.embeddings["val"][:1],
                    "heldout": run.embeddings["heldout"][:1],
                },
                {
                    "train": np.array([1, 2]),
                    "val": np.array([1]),
                    "heldout": np.array([2]),
                },
            )
            with patch(f"{COMMON}.MOVIES_CLEAN_PATH", metadata):
                data = _display_data(small, small.embeddings, ("train", "heldout"))
        self.assertEqual(data["title"].tolist(), ["First", "Second", "Second"])
        self.assertEqual(data["split"].tolist(), ["train", "train", "heldout"])
        self.assertTrue({"TSNE1", "TSNE2", "TSNE3"}.issubset(data.columns))

    def test_2d_plots_mark_heldout_rows(self):
        with TemporaryDirectory() as directory:
            metadata = Path(directory) / "movies.csv"
            metadata.write_text(
                "movieId,title,genres\n1,First,Action\n2,Second,Drama\n3,Third,Comedy\n"
            )
            run = EmbeddingRun(
                Path(directory),
                {
                    "train": np.array([[0.0, 0.0], [1.0, 0.0]]),
                    "val": np.zeros((0, 2)),
                    "heldout": np.array([[0.5, 1.0]]),
                },
                {
                    "train": np.array([1, 2]),
                    "val": np.array([], dtype=int),
                    "heldout": np.array([3]),
                },
            )
            with patch(f"{COMMON}.MOVIES_CLEAN_PATH", metadata):
                data = _display_data(run, run.embeddings, ("train", "heldout"))
                _save_plots(data, TsneConfiguration(2, 10), Path(directory), "AE-A")
            self.assertTrue((Path(directory) / "tsne_2d.png").is_file())
            html = (Path(directory) / "tsne_2d.html").read_text()
            self.assertIn("heldout", html)
            self.assertIn('"symbol":"x"', html.replace(" ", ""))

    def test_output_structure_and_no_overwrite_without_force(self):
        run = synthetic_run()
        report = {"evaluation": {}}
        with TemporaryDirectory() as directory:
            output_root = Path(directory) / "tsne_visualization"

            def save_plots(_data, config, destination, _label):
                if config.n_components == 2:
                    (destination / "tsne_2d.png").write_bytes(b"png")
                (destination / f"tsne_{config.n_components}d.html").write_text("html")

            with patch(
                f"{MODULE}.fit_tsne", return_value=(FakeTsne(), run.embeddings)
            ), patch(f"{MODULE}.evaluate_tsne", return_value=report), patch(
                f"{MODULE}._display_data", return_value=object()
            ), patch(
                f"{MODULE}._save_plots", side_effect=save_plots
            ):
                for config in (TsneConfiguration(2, 10), TsneConfiguration(3, 10)):
                    destination, _ = run_configuration(
                        run, config, output_root=output_root
                    )
                    self.assertTrue(output_complete(destination, config.n_components))
                    self.assertEqual(destination.name, config.label)
                saved = json.loads((destination / "metrics.json").read_text())
                self.assertEqual(saved["configuration"]["fit_split"], "all")
                self.assertEqual(saved["configuration"]["transform_splits"], [])
                self.assertEqual(saved["configuration"]["init"], "pca")
                self.assertEqual(saved["configuration"]["kl_divergence"], 0.25)
                self.assertFalse((destination / "tsne_3d.png").exists())
                with self.assertRaises(FileExistsError):
                    run_configuration(
                        run, TsneConfiguration(2, 10), output_root=output_root
                    )

    def test_comparison_table_matches_umap_layout_plus_k15(self):
        evaluation = {
            "trustworthiness": {"value": 0.9, "sample_size": 20},
            "trustworthiness_k15": {"value": 0.8, "n_neighbors": 9},
            "neighbor_overlap": {
                "train": {"value": 0.5},
                "heldout_to_train": {"value": 0.4},
            },
            "genre_neighbor_jaccard": {
                "train_original": 0.7,
                "train_tsne": 0.6,
                "heldout_original": 0.75,
                "heldout_tsne": 0.65,
            },
        }
        with TemporaryDirectory() as directory:
            path = write_comparison(
                [(TsneConfiguration(2, 30), {"evaluation": evaluation})],
                Path(directory),
            )
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(path.name, "comparison.csv")
        self.assertEqual(
            list(rows[0]),
            [
                "n_components",
                "perplexity",
                "early_exaggeration",
                "metric",
                "random_state",
                "trustworthiness_train_sample",
                "trustworthiness_sample_size",
                "neighbor_overlap_train_sample",
                "neighbor_overlap_heldout_to_train",
                "genre_jaccard_train_original",
                "genre_jaccard_train_tsne",
                "genre_jaccard_heldout_original",
                "genre_jaccard_heldout_tsne",
                "trustworthiness_k15_train_sample",
            ],
        )
        self.assertEqual(rows[0]["trustworthiness_k15_train_sample"], "0.8")

    def test_cli_sweep_filters_and_defaults(self):
        args = _arguments(
            ["--n-components", "2", "--perplexity", "100", "200", "--metric", "cosine"]
        )
        self.assertEqual(args.perplexity, [100, 200])
        self.assertEqual(args.metric, "cosine")
        self.assertEqual(args.comparison_name, "comparison.csv")
        defaults = _arguments([])
        self.assertIsNone(defaults.perplexity)
        self.assertEqual(defaults.metric, "euclidean")

    def test_comparison_merge_keeps_existing_rows_verbatim(self):
        def report(trust, metric="euclidean"):
            return {
                "configuration": {"metric": metric},
                "evaluation": {
                    "trustworthiness": {"value": trust, "sample_size": 20},
                    "trustworthiness_k15": {"value": trust, "n_neighbors": 9},
                    "neighbor_overlap": {
                        "train": {"value": 0.5},
                        "heldout_to_train": {"value": 0.4},
                    },
                    "genre_neighbor_jaccard": {
                        "train_original": 0.7,
                        "train_tsne": 0.6,
                        "heldout_original": 0.75,
                        "heldout_tsne": 0.65,
                    },
                },
            }

        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = write_comparison(
                [
                    (TsneConfiguration(2, 10), report(0.1234567890123)),
                    (TsneConfiguration(2, 30), report(0.2)),
                ],
                root,
            )
            first_lines = path.read_text().splitlines()
            write_comparison(
                [
                    (TsneConfiguration(2, 30), report(0.3)),
                    (TsneConfiguration(2, 100, metric="cosine"), report(0.4, "cosine")),
                ],
                root,
            )
            lines = path.read_text().splitlines()
            with path.open() as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(lines[:2], first_lines[:2])  # header and untouched row
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1]["trustworthiness_train_sample"], "0.3")
        self.assertEqual(rows[2]["metric"], "cosine")
        self.assertEqual(rows[2]["perplexity"], "100")

    def test_cli_accepts_umap_arguments_and_marks_heldout_by_default(self):
        with patch("sys.argv", ["visualize_tsne", "--dry-run"]):
            default_args = _arguments()
        self.assertEqual(default_args.experiment, AE_A_PATH)
        self.assertEqual(tuple(default_args.splits), ("train", "heldout"))
        large_path = Path(
            "results/dimensionality_reduction/ArchitectureAblation/AE_A_large"
        )
        with patch(
            "sys.argv",
            [
                "visualize_tsne",
                "--experiment",
                str(large_path),
                "--n-components",
                "3",
                "--splits",
                "train",
                "--skip-completed",
                "--force",
            ],
        ):
            args = _arguments()
        self.assertEqual(args.experiment, large_path)
        self.assertEqual(args.n_components, [3])
        self.assertEqual(args.splits, ["train"])
        self.assertTrue(args.skip_completed and args.force)

    def test_cluster_cli_defaults_to_largest_2d_perplexity(self):
        with patch(
            "sys.argv", ["visualize_tsne", "--n-components", "2", "--evaluate-clusters"]
        ):
            default = _selected_cluster_configuration(_arguments())
        self.assertEqual(default, TsneConfiguration(2, 50, 12.0))
        with patch(
            "sys.argv",
            [
                "visualize_tsne",
                "--n-components",
                "2",
                "--evaluate-clusters",
                "--perplexity",
                "30",
            ],
        ):
            selected = _selected_cluster_configuration(_arguments())
        self.assertEqual(selected, TsneConfiguration(2, 30))
        cosine = _selected_cluster_configuration(
            _arguments(
                [
                    "--n-components",
                    "2",
                    "--evaluate-clusters",
                    "--perplexity",
                    "200",
                    "--metric",
                    "cosine",
                ]
            )
        )
        self.assertEqual(cosine, TsneConfiguration(2, 200, 12.0, "cosine"))
        with self.assertRaises(ValueError):
            _selected_cluster_configuration(
                _arguments(
                    [
                        "--n-components",
                        "2",
                        "--evaluate-clusters",
                        "--perplexity",
                        "100",
                        "200",
                    ]
                )
            )
        with patch(
            "sys.argv", ["visualize_tsne", "--n-components", "3", "--evaluate-clusters"]
        ):
            with self.assertRaises(ValueError):
                _selected_cluster_configuration(_arguments())

    def test_cluster_evaluation_writes_under_tsne_visualization(self):
        run = synthetic_run(dimensions=2)
        configuration = TsneConfiguration(2, 50)
        genres = np.tile([[1, 0], [0, 1]], (16, 1))
        with TemporaryDirectory() as directory:
            run = EmbeddingRun(Path(directory), run.embeddings, run.movie_ids)
            original = run.path / "tsne_visualization" / configuration.label
            original.mkdir(parents=True)
            (original / "metrics.json").write_text("existing")
            with patch(
                f"{MODULE}.fit_tsne", return_value=(FakeTsne(), run.embeddings)
            ), patch(f"{COMMON}.genre_matrix", return_value=genres), patch(
                f"{COMMON}._genre_names", return_value=["Action", "Drama"]
            ):
                destination = write_cluster_evaluation(run, configuration)
            self.assertEqual(destination, original / "cluster_evaluation")
            self.assertEqual((original / "metrics.json").read_text(), "existing")
            report = json.loads((destination / "train_test_metrics.json").read_text())
            self.assertEqual(report["coordinate_space"], "native 2D t-SNE coordinates")
            self.assertIn("transductive", report["note"])
            for name in ("kmeans", "gmm"):
                self.assertTrue((destination / f"{name}_cluster_details.csv").is_file())
            with self.assertRaises(FileExistsError):
                write_cluster_evaluation(run, configuration)
        with self.assertRaises(ValueError):
            write_cluster_evaluation(run, TsneConfiguration(3, 50))


if __name__ == "__main__":
    unittest.main()

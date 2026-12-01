import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from fake_news.data import COLUMNS, load_articles, prepare_articles
from fake_news.evaluation import make_partitions
from fake_news.models import ModelSpec, build_pipeline, model_specs
from fake_news.text import clean_article


def write_fixture(directory: Path) -> None:
    """Create two small sets of original synthetic article bodies."""
    for filename, body in [
        ("True.csv", "city council public committee reviewed transport reports and published its documented findings"),
        ("Fake.csv", "rumor insists invisible dragons secretly commandeered farms with mysterious unverified reports"),
    ]:
        with (directory / filename).open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(COLUMNS)
            for index in range(30):
                writer.writerow(["Synthetic article", f"{body} qualifier{index:02d}", "News", "May 4, 2017"])


class DataTests(unittest.TestCase):
    def test_normalization(self) -> None:
        self.assertEqual(
            clean_article("  PARIS (Reuters) — The　cafe\u0301 is open &amp; free. https://example.org/story "),
            "The café is open & free.",
        )
        self.assertIn("(Reuters)", clean_article("The report cites (Reuters) later in the article."))

    def test_preparation_removes_duplicate_conflicting_and_short_rows(self) -> None:
        first = "A sample article includes enough words to pass the minimum length"
        second = "Some other article contains more than ten words for this test today"
        raw = pd.DataFrame({
            "text": [first, f" PARIS (Reuters) - {first.upper()} ", second, second, "Short"],
            "label": [1, 1, 1, 0, 0],
        })
        unique, counts = prepare_articles(raw)
        self.assertEqual(unique["body"].tolist(), [first])
        self.assertEqual((counts.short_rows, counts.conflicting_label_rows, counts.duplicate_body_rows), (1, 2, 1))

    def test_loader_reports_missing_columns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "True.csv").write_text("title\nSample\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "missing required columns"):
                load_articles(directory)

    def test_split_is_stratified_disjoint_and_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            write_fixture(directory)
            articles, _ = prepare_articles(load_articles(directory))
        partitions = make_partitions(articles, seed=0)
        repeated = make_partitions(articles, seed=0)
        first = [partitions.train, partitions.validation, partitions.test]
        second = [repeated.train, repeated.validation, repeated.test]
        self.assertEqual([len(part) for part in first], [36, 12, 12])
        keys = set()
        for part, rerun in zip(first, second, strict=True):
            self.assertEqual(part["label"].value_counts().nunique(), 1)
            self.assertTrue(keys.isdisjoint(part["body_key"]))
            self.assertEqual(part["body_key"].tolist(), rerun["body_key"].tolist())
            keys.update(part["body_key"])


class ModelTests(unittest.TestCase):
    def test_pipeline_learns_vocabulary_from_fit_only(self) -> None:
        model = build_pipeline(ModelSpec("tfidf", "linear_svm"), seed=0)
        model.fit(["public record", "public hearings", "hoax rumor", "hoax allegation"], [1, 1, 0, 0])
        self.assertEqual(model.predict(["public holdoutterm"]).tolist(), [1])
        self.assertNotIn("holdoutterm", model.named_steps["vectorizer"].vocabulary_)

    def test_all_notebook_classifier_families_accept_sparse_features(self) -> None:
        train = ["public record", "public hearings", "public report", "hoax rumor", "hoax allegation", "hoax text"]
        labels = [1, 1, 1, 0, 0, 0]
        for spec in model_specs(include_notebook_models=True):
            with self.subTest(model=spec.name):
                model = build_pipeline(spec, seed=0).fit(train, labels)
                self.assertEqual(model.predict(["public filing", "hoax story"]).tolist(), [1, 0])


class CliTests(unittest.TestCase):
    def run_cli(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, "-m", "fake_news", *args], capture_output=True, text=True, check=False
        )

    def test_benchmark_analyze_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            write_fixture(directory)
            evaluation = directory / "benchmark.json"
            profile = directory / "profile.json"
            model = directory / "model.joblib"
            analysis = self.run_cli("analyze", "--data-dir", folder, "--report", str(profile))
            self.assertEqual(analysis.returncode, 0, analysis.stderr)
            self.assertEqual(json.loads(profile.read_text())["cleaning"]["retained_rows"], 60)
            run = self.run_cli(
                "benchmark", "--data-dir", folder, "--report", str(evaluation), "--model-out", str(model)
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            results = json.loads(evaluation.read_text())
            self.assertEqual(results["test"]["articles"], 12)
            self.assertEqual(results["test"]["accuracy"], 1)
            self.assertEqual(results["test_majority"]["accuracy"], 0.5)

            prediction = self.run_cli("predict", "--model", str(model), "--text", "The city council published records")
            self.assertEqual(prediction.returncode, 0, prediction.stderr)
            self.assertEqual(json.loads(prediction.stdout), {"dataset_label": "real"})

    def test_predict_rejects_empty_article_before_loading_model(self) -> None:
        result = self.run_cli("predict", "--model", "unavailable.joblib", "--text", "https://example.org/")
        self.assertEqual(result.returncode, 1)
        self.assertIn("after normalization", result.stderr)


if __name__ == "__main__":
    unittest.main()

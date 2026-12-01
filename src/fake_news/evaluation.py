"""Select on validation data and evaluate the refitted winner once on test data."""

import logging
import platform
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import sklearn
from sklearn import config_context
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import LABELS
from .models import ModelSpec, build_pipeline, majority_baseline, model_specs

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class Partitions:
    """Separate data used to fit, select, and test the classifier."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def make_partitions(articles: pd.DataFrame, seed: int, sample_size: int | None = None) -> Partitions:
    """Create an approximately 60/20/20 stratified split with unique article bodies."""
    if articles["body_key"].duplicated().any():
        raise ValueError("Article bodies must be deduplicated before splitting")
    if sample_size is not None:
        if sample_size < 10 or sample_size > len(articles):
            raise ValueError(f"Sample size must be between 10 and {len(articles)}")
        if sample_size < len(articles):
            articles, _ = train_test_split(
                articles, train_size=sample_size, random_state=seed, stratify=articles["label"]
            )
    counts = articles["label"].value_counts()
    if set(counts.index) != set(LABELS) or (counts < 5).any():
        raise ValueError("The split requires at least five eligible articles for each class")
    development, test = train_test_split(
        articles, test_size=0.20, random_state=seed, stratify=articles["label"]
    )
    train, validation = train_test_split(
        development, test_size=0.25, random_state=seed, stratify=development["label"]
    )
    return Partitions(train, validation, test)


def measure(actual: pd.Series, predicted: np.ndarray) -> dict:
    """Calculate metrics in a fixed fake/real order even for a single-label predictor."""
    labels = list(LABELS)
    report = classification_report(
        actual, predicted, labels=labels, target_names=list(LABELS.values()),
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": accuracy_score(actual, predicted),
        "balanced_accuracy": balanced_accuracy_score(actual, predicted),
        "macro_f1": report["macro avg"]["f1-score"],
        "correct": int(np.count_nonzero(actual.to_numpy() == predicted)),
        "articles": len(actual),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "by_class": {name: report[name] for name in LABELS.values()},
    }


def _score(candidate: Pipeline, split: pd.DataFrame) -> dict:
    # Sparse nearest-neighbor scoring can otherwise allocate a large distance block.
    with config_context(working_memory=128):
        predictions = candidate.predict(split["body"])
    return measure(split["label"], predictions)


def _baseline(fit: pd.DataFrame, target: pd.DataFrame) -> dict:
    model = majority_baseline().fit(fit["body"], fit["label"])
    return measure(target["label"], model.predict(target["body"]))


def _counts(split: pd.DataFrame) -> dict[str, int]:
    return {name: int(split["label"].eq(label).sum()) for label, name in LABELS.items()}


def benchmark(
    partitions: Partitions, seed: int, include_notebook_models: bool = False
) -> tuple[dict, Pipeline]:
    """Compare candidate validation scores, then evaluate the selected test model."""
    train, validation, test = partitions.train, partitions.validation, partitions.test
    candidates: list[tuple[ModelSpec, dict]] = []
    for spec in model_specs(include_notebook_models):
        LOGGER.info("Training %s", spec.name)
        model = build_pipeline(spec, seed).fit(train["body"], train["label"])
        metrics = _score(model, validation)
        LOGGER.info("Validation macro F1 %.4f, accuracy %.4f", metrics["macro_f1"], metrics["accuracy"])
        candidates.append((spec, metrics))
    selected, _ = max(candidates, key=lambda pair: (pair[1]["macro_f1"], pair[1]["accuracy"]))
    development = pd.concat([train, validation], ignore_index=True)
    LOGGER.info("Refitting %s on train and validation data", selected.name)
    model = build_pipeline(selected, seed).fit(development["body"], development["label"])
    test_metrics = _score(model, test)
    LOGGER.info("Test accuracy %.4f (%d/%d)", test_metrics["accuracy"], test_metrics["correct"], len(test))
    report = {
        "seed": seed,
        "selection_metric": "validation macro F1, then validation accuracy",
        "label_order": list(LABELS.values()),
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__},
        "split_counts": {name: _counts(getattr(partitions, name)) for name in ("train", "validation", "test")},
        "validation_majority": _baseline(train, validation),
        "validation_candidates": [
            {"name": spec.name, **asdict(spec), **metrics} for spec, metrics in candidates
        ],
        "selected_model": selected.name,
        "test": test_metrics,
        "test_majority": _baseline(development, test),
    }
    return report, model

"""Render aggregate validation metrics and the held-out confusion matrix."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_benchmark(report: dict, output: Path) -> None:
    """Generate a comparison and confusion matrix from a saved benchmark."""
    vectorizer = {"bow": "Bag of words", "tfidf": "TF-IDF"}
    classifier = {
        "multinomial_nb": "Naive Bayes",
        "linear_svm": "Linear SVM",
        "rbf_svm": "RBF SVM",
        "knn_3": "KNN",
        "cosine_1nn": "Cosine 1-NN",
    }
    candidates = report["validation_candidates"]
    labels = ["Majority class"] + [
        f"{vectorizer[row['features']]} + {classifier[row['estimator']]}" for row in candidates
    ]
    scores = [report["validation_majority"]["macro_f1"]] + [
        row["macro_f1"] for row in candidates
    ]
    colors = ["#64748b"] + [
        "#0e7490" if row["name"] == report["selected_model"] else "#94a3b8"
        for row in candidates
    ]
    figure, (comparison, matrix) = plt.subplots(
        1, 2, figsize=(11.4, max(3.7, len(labels) * 0.34)),
        gridspec_kw={"width_ratios": [1.9, 1]}, layout="constrained",
    )
    bars = comparison.barh(labels, scores, color=colors, height=0.62)
    comparison.bar_label(bars, labels=[f"{score:.3f}" for score in scores], padding=4)
    comparison.set(xlim=(0, 1.13), title="Validation macro F1")
    comparison.set_xticks([0, 0.25, 0.5, 0.75, 1])
    comparison.spines[["top", "right"]].set_visible(False)
    comparison.invert_yaxis()

    counts = np.array(report["test"]["confusion_matrix"])
    row_totals = counts.sum(axis=1, keepdims=True)
    rates = counts / row_totals
    matrix.imshow(rates, cmap="Blues", vmin=0, vmax=1)
    for (row, column), count in np.ndenumerate(counts):
        matrix.text(
            column, row, f"{count:,}", ha="center", va="center",
            color="white" if rates[row, column] > 0.55 else "#0f172a", fontweight="bold",
        )
    class_names = [name.capitalize() for name in report["label_order"]]
    matrix.set_xticks(range(len(class_names)), class_names)
    matrix.set_yticks(range(len(class_names)), class_names)
    matrix.set(xlabel="Predicted label", ylabel="Dataset label", title="Held-out test counts")
    figure.suptitle("ISOT news text classification", fontsize=15, fontweight="bold")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=140, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot_benchmark(json.loads(args.report.read_text(encoding="utf-8")), args.output)


if __name__ == "__main__":
    main()

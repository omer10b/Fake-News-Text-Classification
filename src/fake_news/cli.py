"""Command-line interface for inspecting, benchmarking, and applying the classifier."""

import argparse
import json
import logging
import pickle
from dataclasses import asdict
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from .artifacts import save_model, write_report
from .data import LABELS, describe_corpus, load_articles, prepare_articles, source_fingerprints
from .evaluation import benchmark, make_partitions
from .text import clean_article

LOGGER = logging.getLogger(__name__)


def _analyze(args: argparse.Namespace) -> None:
    raw = load_articles(args.data_dir)
    _, counts = prepare_articles(raw)
    profile = describe_corpus(raw, counts)
    profile["sources_sha256"] = source_fingerprints(args.data_dir)
    write_report(args.report, profile)
    LOGGER.info("Wrote corpus statistics to %s", args.report)


def _benchmark(args: argparse.Namespace) -> None:
    sources = source_fingerprints(args.data_dir)
    articles, counts = prepare_articles(load_articles(args.data_dir))
    partitions = make_partitions(articles, args.seed, args.sample_size)
    report, model = benchmark(partitions, args.seed, args.include_notebook_models)
    report["sources_sha256"] = sources
    report["cleaning"] = asdict(counts)
    report["sample_size"] = args.sample_size
    if args.model_out:
        if args.report.resolve() == args.model_out.resolve():
            raise ValueError("Report and model must use different output files")
        save_model(args.model_out, model)
    write_report(args.report, report)
    LOGGER.info("Wrote evaluation to %s", args.report)


def _predict(args: argparse.Namespace) -> None:
    article = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    body = clean_article(article)
    if not body:
        raise ValueError("Provide article text with content after normalization")
    try:
        classifier = joblib.load(args.model)
    except (EOFError, pickle.UnpicklingError) as error:
        raise ValueError(f"Could not read the model artifact at {args.model}") from error
    if not isinstance(classifier, Pipeline):
        raise ValueError("The model artifact must contain a fitted news classification pipeline")
    check_is_fitted(classifier)
    label = int(classifier.predict([body])[0])
    if label not in LABELS:
        raise ValueError(f"The model returned an unsupported label: {label}")
    print(json.dumps({"dataset_label": LABELS[label]}))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fake-news", description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    analyze = subcommands.add_parser("analyze", help="Summarize the source corpus")
    analyze.add_argument("--data-dir", type=Path, default=Path("data"))
    analyze.add_argument("--report", type=Path, default=Path("runs/corpus-profile.json"))
    analyze.set_defaults(run=_analyze)

    evaluate = subcommands.add_parser("benchmark", help="Train, select, and evaluate a classifier")
    evaluate.add_argument("--data-dir", type=Path, default=Path("data"))
    evaluate.add_argument("--report", type=Path, default=Path("runs/benchmark.json"))
    evaluate.add_argument("--seed", type=int, default=0)
    evaluate.add_argument("--sample-size", type=int, help="Stratified sample after deduplication")
    evaluate.add_argument("--include-notebook-models", action="store_true", help="Include RBF SVM and neighbors")
    evaluate.add_argument("--model-out", type=Path, help="Save the selected fitted pipeline locally")
    evaluate.set_defaults(run=_benchmark)

    predict = subcommands.add_parser("predict", help="Apply a trusted local model artifact")
    predict.add_argument("--model", type=Path, required=True)
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument("--file", type=Path)
    predict.set_defaults(run=_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse arguments, log actionable errors, and return a shell status."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as error:
        LOGGER.error("%s", error)
        return 1
    return 0

"""Write reports and fitted models without exposing partially written files."""

import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline


@contextmanager
def _output_path(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    file_descriptor, filename = tempfile.mkstemp(dir=destination.parent)
    os.close(file_descriptor)
    temporary = Path(filename)
    try:
        yield temporary
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_report(path: Path, report: dict) -> None:
    """Write a UTF-8 JSON report with consistent formatting."""
    if path.suffix.lower() != ".json":
        raise ValueError("The report output must have a .json extension")
    with _output_path(path) as temporary:
        temporary.write_text(
            json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )


def save_model(path: Path, model: Pipeline) -> None:
    """Save the fitted vocabulary and classifier together."""
    if path.suffix.lower() != ".joblib":
        raise ValueError("The model output must have a .joblib extension")
    with _output_path(path) as temporary:
        joblib.dump(model, temporary, compress=3)

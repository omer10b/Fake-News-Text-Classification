"""Load, audit, and deduplicate the two labeled ISOT CSVs."""

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .text import REUTERS_DATELINE, clean_article

LOGGER = logging.getLogger(__name__)
LABELS = {0: "fake", 1: "real"}
SOURCES = {"True.csv": 1, "Fake.csv": 0}
COLUMNS = ("title", "text", "subject", "date")
MIN_WORDS = 10


@dataclass(frozen=True)
class CleaningCounts:
    """One count for each stage that removes rows."""

    input_rows: int
    short_rows: int
    conflicting_label_rows: int
    duplicate_body_rows: int
    retained_rows: int


def load_articles(data_dir: Path) -> pd.DataFrame:
    """Use each CSV's filename as its label and verify the required schema."""
    frames = []
    for filename, label in SOURCES.items():
        path = data_dir / filename
        try:
            frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        except (OSError, ValueError) as error:
            raise ValueError(f"Could not read {path}: {error}") from error
        missing = sorted(set(COLUMNS) - set(frame.columns))
        if missing:
            raise ValueError(f"{filename} is missing required columns: {', '.join(missing)}")
        if frame.empty:
            raise ValueError(f"{filename} contains no articles")
        frames.append(frame.loc[:, list(COLUMNS)].assign(label=label))
    return pd.concat(frames, ignore_index=True)


def source_fingerprints(data_dir: Path) -> dict[str, str]:
    """Record exact source versions without recording paths or article text."""
    hashes = {}
    for filename in SOURCES:
        with (data_dir / filename).open("rb") as source:
            hashes[filename] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes


def prepare_articles(raw: pd.DataFrame) -> tuple[pd.DataFrame, CleaningCounts]:
    """Drop short texts and ensure each normalized body can enter only one split."""
    articles = pd.DataFrame({
        "body": raw["text"].map(clean_article),
        "label": raw["label"],
    })
    eligible = articles["body"].str.split().str.len().ge(MIN_WORDS)
    articles = articles.loc[eligible].copy()
    articles["body_key"] = articles["body"].map(
        lambda body: hashlib.sha256(body.casefold().encode("utf-8")).hexdigest()
    )
    label_counts = articles.groupby("body_key")["label"].transform("nunique")
    consistent = articles.loc[label_counts.eq(1)]
    unique = consistent.drop_duplicates("body_key", keep="first").reset_index(drop=True)
    counts = CleaningCounts(
        input_rows=len(raw),
        short_rows=int((~eligible).sum()),
        conflicting_label_rows=len(articles) - len(consistent),
        duplicate_body_rows=len(consistent) - len(unique),
        retained_rows=len(unique),
    )
    LOGGER.info(
        "Prepared %d of %d articles (short: %d, conflicting: %d, duplicate: %d)",
        counts.retained_rows, counts.input_rows, counts.short_rows,
        counts.conflicting_label_rows, counts.duplicate_body_rows,
    )
    return unique, counts


def describe_corpus(raw: pd.DataFrame, cleaning: CleaningCounts) -> dict:
    """Summarize class counts, source markers, dates, lengths, and raw duplicates."""
    by_label = {}
    for label, name in LABELS.items():
        rows = raw.loc[raw["label"].eq(label)]
        dates = pd.to_datetime(rows["date"].str.strip(), format="mixed", errors="coerce")
        years = dates.dt.year.astype("Int64").astype("string").fillna("unparsed")
        word_counts = rows["text"].str.split().str.len()
        by_label[name] = {
            "rows": len(rows),
            "blank_cells": {
                column: int(rows[column].str.strip().eq("").sum()) for column in COLUMNS
            },
            "subjects": rows["subject"].value_counts().sort_index().to_dict(),
            "years": years.value_counts().sort_index().to_dict(),
            "median_body_words": float(word_counts.median()),
            "reuters_datelines": int(
                rows["text"].str.strip().str.match(REUTERS_DATELINE).sum()
            ),
            "exact_duplicate_rows": int(rows.duplicated().sum()),
        }
    return {"classes": by_label, "cleaning": asdict(cleaning)}

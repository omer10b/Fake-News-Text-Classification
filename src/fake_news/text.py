"""The article normalization shared by training and inference."""

import html
import re
import unicodedata

REUTERS_DATELINE = re.compile(
    r"^(?:[^.!?\n]{0,100}?\s+)?\(\s*reuters\s*\)\s*[-–—:]\s*", re.IGNORECASE
)
URL = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)


def clean_article(body: str) -> str:
    """Normalize Unicode and whitespace, and remove URLs and a leading Reuters dateline."""
    text = unicodedata.normalize("NFKC", html.unescape(body)).strip()
    text = REUTERS_DATELINE.sub("", text, count=1)
    return " ".join(URL.sub(" ", text).split())

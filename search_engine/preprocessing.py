"""Text preprocessing utilities for LexiSearch.

The module intentionally uses only the Python standard library so that the
project is easy to run in a classroom or GitHub Classroom environment.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, List

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this",
    "to", "was", "were", "with", "without", "into", "over", "under", "using",
    "used", "use", "between", "across", "about", "after", "before", "can",
    "could", "should", "would", "will", "may", "might", "we", "our", "their",
    "them", "they", "you", "your", "not", "no", "if", "then", "than", "also",
}

_SUFFIX_RULES = (
    ("ization", "ize"),
    ("ational", "ate"),
    ("fulness", "ful"),
    ("iveness", "ive"),
    ("tional", "tion"),
    ("biliti", "ble"),
    ("icate", "ic"),
    ("ative", ""),
    ("alize", "al"),
    ("iciti", "ic"),
    ("ical", "ic"),
    ("ness", ""),
    ("ment", ""),
    ("ingly", ""),
    ("edly", ""),
    ("ing", ""),
    ("ed", ""),
    ("ies", "y"),
    ("s", ""),
)


def normalize(text: str) -> str:
    """Lowercase and normalize Unicode text to plain ASCII where possible."""
    if not isinstance(text, str):
        text = str(text)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    return text.lower()


def simple_stem(token: str) -> str:
    """A compact, deterministic suffix stemmer.

    This is not intended to replace Porter stemming. It is enough for this
    project because the sample benchmark uses controlled technical vocabulary,
    and avoiding external dependencies makes the implementation reproducible.
    """
    if len(token) <= 3:
        return token
    for suffix, replacement in _SUFFIX_RULES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)] + replacement
    return token


def tokenize(text: str, *, remove_stopwords: bool = True, stem: bool = True) -> List[str]:
    """Tokenize text into normalized terms."""
    normalized = normalize(text)
    terms = TOKEN_RE.findall(normalized)
    if remove_stopwords:
        terms = [t for t in terms if t not in STOPWORDS]
    if stem:
        terms = [simple_stem(t) for t in terms]
    return [t for t in terms if len(t) > 1]


def unique_preserve_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out: List[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out

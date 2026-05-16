"""High-level search engine wrapper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .index import InvertedIndex, Document, load_jsonl_documents
from .ranking import bm25, boolean_or_count, explain, hybrid, hybrid_prf, tfidf_cosine


@dataclass
class SearchResult:
    doc_id: str
    score: float
    title: str
    snippet: str
    explanation: List[Tuple[str, float, int]]


class LexiSearchEngine:
    def __init__(self, index: InvertedIndex):
        self.index = index

    @classmethod
    def from_jsonl(cls, path: str) -> "LexiSearchEngine":
        return cls(InvertedIndex.from_documents(load_jsonl_documents(path)))

    def search(self, query: str, *, method: str = "hybrid_prf", top_k: int = 10) -> List[SearchResult]:
        method = method.lower()
        if method == "bm25":
            ranking = bm25(self.index, query)
        elif method in {"tfidf", "tfidf_cosine", "cosine"}:
            ranking = tfidf_cosine(self.index, query)
        elif method in {"boolean", "or"}:
            ranking = boolean_or_count(self.index, query)
        elif method == "hybrid":
            ranking = hybrid(self.index, query)
        elif method in {"hybrid_prf", "prf"}:
            ranking = hybrid_prf(self.index, query)
        else:
            raise ValueError(f"Unknown ranking method: {method}")
        results: List[SearchResult] = []
        for doc_id, score in ranking[:top_k]:
            doc = self.index.documents[doc_id]
            results.append(
                SearchResult(
                    doc_id=doc_id,
                    score=score,
                    title=doc.title,
                    snippet=_make_snippet(doc.body, query),
                    explanation=explain(self.index, query, doc_id),
                )
            )
        return results


def _make_snippet(body: str, query: str, width: int = 230) -> str:
    # Compact snippet generation: choose the first sentence containing any raw query word.
    raw_terms = {t.lower() for t in query.split() if len(t) > 2}
    sentences = [s.strip() for s in body.replace("\n", " ").split(".") if s.strip()]
    for sentence in sentences:
        lowered = sentence.lower()
        if any(term in lowered for term in raw_terms):
            return _trim(sentence, width)
    return _trim(body, width)


def _trim(text: str, width: int) -> str:
    text = " ".join(text.split())
    if len(text) <= width:
        return text
    return text[: width - 3].rstrip() + "..."

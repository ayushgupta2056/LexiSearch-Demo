"""Inverted index and collection statistics for LexiSearch."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, MutableMapping, Tuple
import json
import math

from .preprocessing import tokenize


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    body: str
    metadata: Mapping[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.title} {self.body}"


@dataclass
class InvertedIndex:
    documents: Dict[str, Document] = field(default_factory=dict)
    postings: Dict[str, Dict[str, int]] = field(default_factory=lambda: defaultdict(dict))
    doc_lengths: Dict[str, int] = field(default_factory=dict)
    term_vectors: Dict[str, Counter] = field(default_factory=dict)
    avg_doc_length: float = 0.0

    @classmethod
    def from_documents(cls, documents: Iterable[Document]) -> "InvertedIndex":
        index = cls()
        for document in documents:
            index.add_document(document)
        index.finalize()
        return index

    def add_document(self, document: Document) -> None:
        if document.doc_id in self.documents:
            raise ValueError(f"Duplicate document id: {document.doc_id}")
        terms = tokenize(document.text)
        tf = Counter(terms)
        self.documents[document.doc_id] = document
        self.term_vectors[document.doc_id] = tf
        self.doc_lengths[document.doc_id] = sum(tf.values())
        for term, freq in tf.items():
            self.postings[term][document.doc_id] = freq

    def finalize(self) -> None:
        if self.documents:
            self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.documents)
        else:
            self.avg_doc_length = 0.0

    @property
    def num_docs(self) -> int:
        return len(self.documents)

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, {}))

    def bm25_idf(self, term: str) -> float:
        df = self.document_frequency(term)
        if df == 0 or self.num_docs == 0:
            return 0.0
        return math.log(1.0 + (self.num_docs - df + 0.5) / (df + 0.5))

    def tfidf_idf(self, term: str) -> float:
        df = self.document_frequency(term)
        if df == 0 or self.num_docs == 0:
            return 0.0
        return math.log(self.num_docs / df) + 1.0

    def candidate_docs(self, terms: Iterable[str]) -> set[str]:
        candidates: set[str] = set()
        for term in terms:
            candidates.update(self.postings.get(term, {}).keys())
        return candidates

    def to_dict(self) -> Dict[str, object]:
        return {
            "documents": [
                {"doc_id": d.doc_id, "title": d.title, "body": d.body, "metadata": dict(d.metadata)}
                for d in self.documents.values()
            ],
            "avg_doc_length": self.avg_doc_length,
        }


def load_jsonl_documents(path: str | Path) -> List[Document]:
    docs: List[Document] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            try:
                docs.append(
                    Document(
                        doc_id=str(obj["doc_id"]),
                        title=str(obj["title"]),
                        body=str(obj["body"]),
                        metadata=obj.get("metadata", {}),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"Missing required key {exc} on line {line_no}") from exc
    return docs


def save_index_summary(index: InvertedIndex, path: str | Path) -> None:
    summary = {
        "num_docs": index.num_docs,
        "vocabulary_size": len(index.postings),
        "avg_doc_length": round(index.avg_doc_length, 3),
        "doc_lengths": index.doc_lengths,
        "top_terms_by_df": sorted(
            ((term, len(postings)) for term, postings in index.postings.items()),
            key=lambda x: (-x[1], x[0]),
        )[:50],
    }
    Path(path).write_text(json.dumps(summary, indent=2), encoding="utf-8")

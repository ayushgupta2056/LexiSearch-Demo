"""Ranking functions for lexical and hybrid retrieval."""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple
import math

from .index import InvertedIndex
from .preprocessing import tokenize, unique_preserve_order

ScoreList = List[Tuple[str, float]]


def _weighted_query_terms(query: str | Mapping[str, float] | Sequence[str]) -> Dict[str, float]:
    if isinstance(query, str):
        return dict(Counter(tokenize(query)))
    if isinstance(query, Mapping):
        return {str(k): float(v) for k, v in query.items() if float(v) > 0}
    return dict(Counter(query))


def normalize_scores(scores: Mapping[str, float]) -> Dict[str, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if math.isclose(lo, hi):
        return {doc_id: 1.0 for doc_id in scores}
    return {doc_id: (score - lo) / (hi - lo) for doc_id, score in scores.items()}


def bm25(index: InvertedIndex, query: str | Mapping[str, float] | Sequence[str], *, k1: float = 1.2, b: float = 0.75) -> ScoreList:
    q_weights = _weighted_query_terms(query)
    scores: Dict[str, float] = defaultdict(float)
    if index.num_docs == 0:
        return []
    avgdl = index.avg_doc_length or 1.0
    for term, q_weight in q_weights.items():
        postings = index.postings.get(term, {})
        idf = index.bm25_idf(term)
        for doc_id, tf in postings.items():
            dl = index.doc_lengths[doc_id]
            denom = tf + k1 * (1.0 - b + b * dl / avgdl)
            scores[doc_id] += q_weight * idf * ((tf * (k1 + 1.0)) / denom)
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def tfidf_cosine(index: InvertedIndex, query: str | Mapping[str, float] | Sequence[str]) -> ScoreList:
    q_weights_raw = _weighted_query_terms(query)
    q_weights: Dict[str, float] = {}
    for term, weight in q_weights_raw.items():
        idf = index.tfidf_idf(term)
        if idf > 0:
            q_weights[term] = (1.0 + math.log(weight)) * idf if weight > 0 else 0.0
    q_norm = math.sqrt(sum(v * v for v in q_weights.values())) or 1.0
    scores: Dict[str, float] = defaultdict(float)
    doc_norms: Dict[str, float] = defaultdict(float)
    for doc_id, tf in index.term_vectors.items():
        for term, freq in tf.items():
            idf = index.tfidf_idf(term)
            w = (1.0 + math.log(freq)) * idf
            doc_norms[doc_id] += w * w
    for term, q_weight in q_weights.items():
        postings = index.postings.get(term, {})
        idf = index.tfidf_idf(term)
        for doc_id, freq in postings.items():
            d_weight = (1.0 + math.log(freq)) * idf
            scores[doc_id] += q_weight * d_weight
    cosine_scores = {
        doc_id: dot / ((math.sqrt(doc_norms[doc_id]) or 1.0) * q_norm)
        for doc_id, dot in scores.items()
    }
    return sorted(cosine_scores.items(), key=lambda x: (-x[1], x[0]))


def boolean_or_count(index: InvertedIndex, query: str | Mapping[str, float] | Sequence[str]) -> ScoreList:
    terms = _weighted_query_terms(query)
    scores: Dict[str, float] = defaultdict(float)
    for term, weight in terms.items():
        for doc_id, freq in index.postings.get(term, {}).items():
            scores[doc_id] += min(freq, 3) * weight
    return sorted(scores.items(), key=lambda x: (-x[1], x[0]))


def hybrid(index: InvertedIndex, query: str | Mapping[str, float] | Sequence[str], *, alpha: float = 0.65) -> ScoreList:
    bm25_scores = dict(bm25(index, query))
    tfidf_scores = dict(tfidf_cosine(index, query))
    bm25_norm = normalize_scores(bm25_scores)
    tfidf_norm = normalize_scores(tfidf_scores)
    doc_ids = set(bm25_norm) | set(tfidf_norm)
    combined = {
        doc_id: alpha * bm25_norm.get(doc_id, 0.0) + (1.0 - alpha) * tfidf_norm.get(doc_id, 0.0)
        for doc_id in doc_ids
    }
    return sorted(combined.items(), key=lambda x: (-x[1], x[0]))


def expand_query_prf(index: InvertedIndex, query: str, *, top_k: int = 3, expansion_terms: int = 4, expansion_weight: float = 0.35) -> Dict[str, float]:
    """Pseudo relevance feedback using terms from the top hybrid documents."""
    base_terms = Counter(tokenize(query))
    expanded: Dict[str, float] = {term: float(weight) for term, weight in base_terms.items()}
    initial = hybrid(index, query)[:top_k]
    term_gain: Dict[str, float] = defaultdict(float)
    for rank, (doc_id, score) in enumerate(initial, start=1):
        rank_discount = 1.0 / rank
        for term, freq in index.term_vectors[doc_id].items():
            if term in base_terms:
                continue
            idf = index.tfidf_idf(term)
            term_gain[term] += rank_discount * (1.0 + math.log(freq)) * idf * (0.5 + score)
    for term, gain in sorted(term_gain.items(), key=lambda x: (-x[1], x[0]))[:expansion_terms]:
        expanded[term] = expanded.get(term, 0.0) + expansion_weight
    return expanded


def hybrid_prf(index: InvertedIndex, query: str, *, alpha: float = 0.65) -> ScoreList:
    expanded = expand_query_prf(index, query)
    return hybrid(index, expanded, alpha=alpha)


def explain(index: InvertedIndex, query: str, doc_id: str, *, top_terms: int = 5) -> List[Tuple[str, float, int]]:
    """Return term-level BM25 contributions for one query-document pair."""
    q_weights = _weighted_query_terms(query)
    if doc_id not in index.documents:
        raise KeyError(f"Unknown doc_id: {doc_id}")
    avgdl = index.avg_doc_length or 1.0
    dl = index.doc_lengths[doc_id]
    contributions: List[Tuple[str, float, int]] = []
    for term, q_weight in q_weights.items():
        tf = index.postings.get(term, {}).get(doc_id, 0)
        if tf <= 0:
            continue
        idf = index.bm25_idf(term)
        denom = tf + 1.2 * (1.0 - 0.75 + 0.75 * dl / avgdl)
        contribution = q_weight * idf * ((tf * 2.2) / denom)
        contributions.append((term, contribution, tf))
    return sorted(contributions, key=lambda x: (-x[1], x[0]))[:top_terms]

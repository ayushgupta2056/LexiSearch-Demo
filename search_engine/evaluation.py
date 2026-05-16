"""Evaluation metrics for ranked retrieval experiments."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple
import json
import math

Ranking = Sequence[Tuple[str, float]]
Qrels = Mapping[str, Mapping[str, int]]


def precision_at_k(ranking: Ranking, relevant: Mapping[str, int], k: int = 5) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    top = ranking[:k]
    if not top:
        return 0.0
    hits = sum(1 for doc_id, _ in top if relevant.get(doc_id, 0) > 0)
    return hits / k


def recall_at_k(ranking: Ranking, relevant: Mapping[str, int], k: int = 10) -> float:
    relevant_docs = {doc_id for doc_id, grade in relevant.items() if grade > 0}
    if not relevant_docs:
        return 0.0
    retrieved = {doc_id for doc_id, _ in ranking[:k]}
    return len(relevant_docs & retrieved) / len(relevant_docs)


def average_precision(ranking: Ranking, relevant: Mapping[str, int]) -> float:
    relevant_docs = {doc_id for doc_id, grade in relevant.items() if grade > 0}
    if not relevant_docs:
        return 0.0
    hits = 0
    total = 0.0
    for rank, (doc_id, _) in enumerate(ranking, start=1):
        if doc_id in relevant_docs:
            hits += 1
            total += hits / rank
    return total / len(relevant_docs)


def reciprocal_rank(ranking: Ranking, relevant: Mapping[str, int]) -> float:
    for rank, (doc_id, _) in enumerate(ranking, start=1):
        if relevant.get(doc_id, 0) > 0:
            return 1.0 / rank
    return 0.0


def dcg_at_k(ranking: Ranking, relevant: Mapping[str, int], k: int = 10) -> float:
    total = 0.0
    for rank, (doc_id, _) in enumerate(ranking[:k], start=1):
        rel = relevant.get(doc_id, 0)
        if rel <= 0:
            continue
        total += (2**rel - 1) / math.log2(rank + 1)
    return total


def ndcg_at_k(ranking: Ranking, relevant: Mapping[str, int], k: int = 10) -> float:
    ideal_order = sorted(relevant.items(), key=lambda x: (-x[1], x[0]))
    ideal_ranking = [(doc_id, float(grade)) for doc_id, grade in ideal_order]
    ideal = dcg_at_k(ideal_ranking, relevant, k)
    if ideal <= 0:
        return 0.0
    return dcg_at_k(ranking, relevant, k) / ideal


def evaluate_run(run: Mapping[str, Ranking], qrels: Qrels) -> Dict[str, float]:
    per_query = []
    for query_id, relevant in qrels.items():
        ranking = run.get(query_id, [])
        per_query.append(
            {
                "precision_at_5": precision_at_k(ranking, relevant, 5),
                "recall_at_10": recall_at_k(ranking, relevant, 10),
                "map": average_precision(ranking, relevant),
                "mrr": reciprocal_rank(ranking, relevant),
                "ndcg_at_10": ndcg_at_k(ranking, relevant, 10),
            }
        )
    if not per_query:
        return {"precision_at_5": 0.0, "recall_at_10": 0.0, "map": 0.0, "mrr": 0.0, "ndcg_at_10": 0.0}
    return {
        metric: sum(row[metric] for row in per_query) / len(per_query)
        for metric in per_query[0]
    }


def load_queries(path: str | Path) -> List[Dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_qrels(path: str | Path) -> Dict[str, Dict[str, int]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {qid: {doc_id: int(grade) for doc_id, grade in rels.items()} for qid, rels in data.items()}

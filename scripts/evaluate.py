#!/usr/bin/env python3
"""Evaluate Boolean, TF-IDF, BM25, hybrid, and hybrid+PRF runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Callable, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_engine.index import InvertedIndex, load_jsonl_documents
from search_engine.ranking import bm25, boolean_or_count, hybrid, hybrid_prf, tfidf_cosine
from search_engine.evaluation import evaluate_run, load_queries, load_qrels


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate LexiSearch ranking methods")
    parser.add_argument("--data", default=str(ROOT / "data" / "documents.jsonl"))
    parser.add_argument("--queries", default=str(ROOT / "data" / "queries.json"))
    parser.add_argument("--qrels", default=str(ROOT / "data" / "qrels.json"))
    parser.add_argument("--out-json", default=str(ROOT / "results" / "evaluation_metrics.json"))
    parser.add_argument("--out-csv", default=str(ROOT / "results" / "evaluation_metrics.csv"))
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    index = InvertedIndex.from_documents(load_jsonl_documents(args.data))
    queries = load_queries(args.queries)
    qrels = load_qrels(args.qrels)

    methods: Dict[str, Callable] = {
        "Boolean OR count": boolean_or_count,
        "TF-IDF cosine": tfidf_cosine,
        "BM25": bm25,
        "Hybrid BM25+TF-IDF": hybrid,
        "Hybrid + PRF": hybrid_prf,
    }

    all_metrics: Dict[str, Dict[str, float]] = {}
    run_examples: Dict[str, List[str]] = {}
    for method_name, ranker in methods.items():
        run = {}
        for query_obj in queries:
            qid = query_obj["query_id"]
            ranking = ranker(index, query_obj["query"])[: args.top_k]
            run[qid] = ranking
        all_metrics[method_name] = evaluate_run(run, qrels)
        first_q = queries[0]["query_id"]
        run_examples[method_name] = [doc_id for doc_id, _score in run[first_q][:5]]

    result = {"metrics": all_metrics, "top5_example_for_q1": run_examples}
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")

    with Path(args.out_csv).open("w", encoding="utf-8", newline="") as f:
        fieldnames = ["method", "precision_at_5", "recall_at_10", "map", "mrr", "ndcg_at_10"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for method_name, metrics in all_metrics.items():
            row = {"method": method_name}
            row.update({k: round(v, 4) for k, v in metrics.items()})
            writer.writerow(row)

    print(json.dumps(result, indent=2))
    print(f"Wrote {args.out_json}")
    print(f"Wrote {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

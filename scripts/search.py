#!/usr/bin/env python3
"""Run an interactive or one-shot LexiSearch query."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_engine import LexiSearchEngine


def main() -> int:
    parser = argparse.ArgumentParser(description="Search the LexiSearch sample corpus")
    parser.add_argument("query", nargs="*", help="Query text. Leave empty for interactive mode.")
    parser.add_argument("--data", default=str(ROOT / "data" / "documents.jsonl"), help="Path to documents.jsonl")
    parser.add_argument("--method", default="hybrid_prf", choices=["boolean", "tfidf", "bm25", "hybrid", "hybrid_prf"], help="Ranking method")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to show")
    args = parser.parse_args()

    engine = LexiSearchEngine.from_jsonl(args.data)
    query = " ".join(args.query).strip()
    if query:
        show_results(engine, query, args.method, args.top_k)
        return 0

    print("LexiSearch interactive mode. Type 'exit' to quit.")
    while True:
        query = input("query> ").strip()
        if query.lower() in {"exit", "quit", "q"}:
            break
        if not query:
            continue
        show_results(engine, query, args.method, args.top_k)
    return 0


def show_results(engine: LexiSearchEngine, query: str, method: str, top_k: int) -> None:
    print(f"\nMethod: {method} | Query: {query}\n")
    for rank, result in enumerate(engine.search(query, method=method, top_k=top_k), start=1):
        terms = ", ".join(f"{term}:{score:.2f}" for term, score, _tf in result.explanation) or "n/a"
        print(f"{rank:>2}. {result.doc_id}  score={result.score:.4f}  {result.title}")
        print(f"    {result.snippet}")
        print(f"    evidence: {terms}\n")


if __name__ == "__main__":
    raise SystemExit(main())

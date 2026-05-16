#!/usr/bin/env python3
"""Build and summarize the LexiSearch inverted index."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from search_engine.index import InvertedIndex, load_jsonl_documents, save_index_summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Build an index summary")
    parser.add_argument("--data", default=str(ROOT / "data" / "documents.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "results" / "index_summary.json"))
    args = parser.parse_args()
    docs = load_jsonl_documents(args.data)
    index = InvertedIndex.from_documents(docs)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_index_summary(index, args.out)
    print(f"Indexed {index.num_docs} documents")
    print(f"Vocabulary size: {len(index.postings)}")
    print(f"Average document length: {index.avg_doc_length:.2f} tokens")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

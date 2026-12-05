#!/usr/bin/env python3
"""Measure hit rate@k for keyword and configured retrieval on labeled JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from building_violations_agent.config import Settings
from building_violations_agent.data import load_records
from building_violations_agent.evaluation import load_jsonl, retrieval_hit_rate
from building_violations_agent.retrieval import ViolationRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Local CSV or Parquet records")
    parser.add_argument("--labels", type=Path, required=True, help="JSONL query/relevant-ID labels")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--backend", choices=("keyword", "semantic", "auto"), default="keyword")
    parser.add_argument("--vector-store", type=Path, default=Path("data/eval-chroma"))
    args = parser.parse_args()
    labels = load_jsonl(str(args.labels))
    data = load_records(args.data)
    settings = Settings.from_env()
    keyword = ViolationRetriever(data, backend="keyword")
    selected = ViolationRetriever(
        data,
        backend=args.backend,
        vector_store_path=args.vector_store,
        embedding_model=settings.embedding_model,
    )
    report = {
        "query_count": len(labels),
        "k": args.k,
        "keyword_hit_rate_at_k": retrieval_hit_rate(labels, keyword, k=args.k),
        "selected_backend": selected.backend,
        "selected_hit_rate_at_k": retrieval_hit_rate(labels, selected, k=args.k),
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

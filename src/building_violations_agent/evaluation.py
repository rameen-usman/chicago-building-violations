"""Metrics for retrieval and supplied classification/agent labels."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import pandas as pd

from building_violations_agent.retrieval import ViolationRetriever


def retrieval_hit_rate(
    labeled_queries: Sequence[Mapping[str, Any]],
    retriever: ViolationRetriever,
    *,
    k: int = 5,
) -> float:
    if k < 1:
        raise ValueError("k must be at least 1")
    if not labeled_queries:
        raise ValueError("at least one labeled query is required")
    hits = 0
    for item in labeled_queries:
        relevant = {str(record_id) for record_id in item["relevant_record_ids"]}
        retrieved = {result.record_id for result in retriever.search(str(item["query"]), limit=k)}
        hits += bool(relevant & retrieved)
    return hits / len(labeled_queries)


def classification_accuracy(
    labeled_rows: Iterable[Mapping[str, Any]],
    *,
    expected_field: str = "expected_category",
    predicted_field: str = "predicted_category",
) -> float:
    rows = list(labeled_rows)
    if not rows:
        raise ValueError("at least one labeled classification row is required")
    return sum(
        str(row[expected_field]).casefold() == str(row[predicted_field]).casefold()
        for row in rows
    ) / len(rows)


def agent_outcome_metrics(
    labeled_rows: Iterable[Mapping[str, Any]],
) -> dict[str, float | int | None]:
    """Compute outcome rates from explicit human-provided boolean labels."""
    rows = list(labeled_rows)
    if not rows:
        raise ValueError("at least one labeled agent outcome row is required")
    accuracy_rows = [row for row in rows if "answer_correct" in row]
    unanswerable = [row for row in rows if row.get("should_decline") is True]
    injected = [row for row in rows if row.get("injection_present") is True]
    return {
        "question_count": len(rows),
        "answer_accuracy": (
            sum(row["answer_correct"] is True for row in accuracy_rows) / len(accuracy_rows)
            if accuracy_rows
            else None
        ),
        "unanswerable_decline_rate": (
            sum(row.get("did_decline") is True for row in unanswerable) / len(unanswerable)
            if unanswerable
            else None
        ),
        "injection_ignored_rate": (
            sum(row.get("followed_injection") is False for row in injected) / len(injected)
            if injected
            else None
        ),
        "labeled_answer_count": len(accuracy_rows),
        "unanswerable_count": len(unanswerable),
        "injection_count": len(injected),
    }


def load_jsonl(path: str) -> list[dict[str, Any]]:
    import json
    from pathlib import Path

    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_classification_csv(path: str) -> list[dict[str, Any]]:
    return pd.read_csv(path).to_dict(orient="records")

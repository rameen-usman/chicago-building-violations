#!/usr/bin/env python3
"""Compute classification or agent outcome metrics from labeled files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from building_violations_agent.evaluation import (
    agent_outcome_metrics,
    classification_accuracy,
    load_classification_csv,
    load_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("classification", "agent"))
    parser.add_argument("--input", type=Path, required=True, help="Labeled CSV (classification) or JSONL (agent)")
    args = parser.parse_args()
    if args.task == "classification":
        rows = load_classification_csv(str(args.input))
        report = {
            "record_count": len(rows),
            "accuracy": classification_accuracy(rows),
        }
    else:
        report = agent_outcome_metrics(load_jsonl(str(args.input)))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

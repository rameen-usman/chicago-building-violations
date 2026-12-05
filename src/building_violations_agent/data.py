"""Dataset column normalization and local loading helpers."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

ALIASES: dict[str, tuple[str, ...]] = {
    "record_id": ("record_id", "violation_id", "violationid", "id", "socrata_id"),
    "violation_date": ("violation_date", "date", "created_date"),
    "violation_description": (
        "violation_description",
        "description",
        "violation_text",
        "violation",
    ),
    "address": ("address", "property_address", "violation_location", "location"),
    "property_id": ("property_id", "pin", "parcel_id", "property_pin"),
    "violation_type": ("violation_type", "inspection_category", "category"),
}


def _column_name(value: Any) -> str:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")
    return normalized


def _stable_row_id(row: pd.Series) -> str:
    serialized = json.dumps(row.to_dict(), sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()[:20]


def normalize_records(records: pd.DataFrame) -> pd.DataFrame:
    """Add canonical columns while preserving the original Socrata fields."""
    frame = records.copy()
    frame.columns = [_column_name(column) for column in frame.columns]

    for canonical, aliases in ALIASES.items():
        if canonical in frame.columns:
            continue
        source = next((name for name in aliases if name in frame.columns), None)
        if source is not None:
            frame[canonical] = frame[source]
        else:
            frame[canonical] = None

    frame["record_id"] = frame["record_id"].where(frame["record_id"].notna(), None)
    missing_ids = frame["record_id"].isna() | frame["record_id"].astype(str).str.strip().eq("")
    if missing_ids.any():
        frame.loc[missing_ids, "record_id"] = frame.loc[missing_ids].apply(_stable_row_id, axis=1)
    frame["record_id"] = frame["record_id"].astype(str)
    frame["violation_description"] = frame["violation_description"].fillna("").astype(str)
    frame["address"] = frame["address"].fillna("").astype(str)
    frame["property_id"] = frame["property_id"].fillna("").astype(str)
    frame["violation_date"] = pd.to_datetime(frame["violation_date"], errors="coerce")
    return frame


def load_records(path: Path | str) -> pd.DataFrame:
    """Load a local CSV or Parquet dataset and normalize its column names."""
    source = Path(path)
    if source.suffix.lower() in {".parquet", ".pq"}:
        records = pd.read_parquet(source)
    else:
        records = pd.read_csv(source, low_memory=False)
    return normalize_records(records)


def save_records(records: pd.DataFrame, path: Path | str) -> Path:
    """Persist records locally; Parquet requires the optional pyarrow extra."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() in {".parquet", ".pq"}:
        records.to_parquet(destination, index=False)
    else:
        records.to_csv(destination, index=False)
    return destination

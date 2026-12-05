"""Environment-backed settings for ingestion, retrieval, and the API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _optional_int(value: str | None) -> int | None:
    if value is None or value.strip() == "":
        return None
    return int(value)


def _boolean(value: str | None, default: bool = False) -> bool:
    if value is None or value.strip() == "":
        return default
    normalized = value.strip().casefold()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Expected a boolean environment value, got {value!r}")


@dataclass(frozen=True)
class Settings:
    dataset_id: str = "22u3-xenr"
    socrata_domain: str = "data.cityofchicago.org"
    socrata_app_token: str | None = None
    page_size: int = 50_000
    max_records: int | None = None
    since_date: str | None = None
    date_column: str = "violation_date"
    newest_first: bool = False
    data_path: Path = Path("data/violations.csv")
    retrieval_backend: str = "keyword"
    vector_store_path: Path = Path("data/chroma")
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    anthropic_api_key: str | None = None
    anthropic_model: str = "claude-haiku-5-5"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            dataset_id=os.getenv("SOCRATA_DATASET_ID", "22u3-xenr"),
            socrata_domain=os.getenv("SOCRATA_DOMAIN", "data.cityofchicago.org"),
            socrata_app_token=os.getenv("SOCRATA_APP_TOKEN") or None,
            page_size=int(os.getenv("SOCRATA_PAGE_SIZE", "50000")),
            max_records=_optional_int(os.getenv("SOCRATA_MAX_RECORDS")),
            since_date=os.getenv("SOCRATA_SINCE_DATE") or None,
            date_column=os.getenv("SOCRATA_DATE_COLUMN", "violation_date"),
            newest_first=_boolean(os.getenv("SOCRATA_NEWEST_FIRST")),
            data_path=Path(os.getenv("VIOLATIONS_DATA_PATH", "data/violations.csv")),
            retrieval_backend=os.getenv("VIOLATIONS_RETRIEVAL_BACKEND", "keyword").lower(),
            vector_store_path=Path(os.getenv("VIOLATIONS_VECTOR_STORE_PATH", "data/chroma")),
            embedding_model=os.getenv(
                "VIOLATIONS_EMBEDDING_MODEL",
                "sentence-transformers/all-MiniLM-L6-v2",
            ),
            anthropic_api_key=os.getenv("ANTHROPIC_API_KEY") or None,
            anthropic_model=os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        )

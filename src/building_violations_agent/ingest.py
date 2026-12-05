"""Bounded ingestion from the City of Chicago Socrata API."""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from building_violations_agent.config import Settings
from building_violations_agent.data import normalize_records, save_records


def _validate_date(value: str | None) -> str | None:
    if value is None:
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as exc:
        raise ValueError("since_date must be an ISO date (YYYY-MM-DD)") from exc


def fetch_socrata_records(
    settings: Settings,
    *,
    since_date: str | None = None,
    max_records: int | None = None,
    page_size: int | None = None,
    timeout: float = 30,
) -> pd.DataFrame:
    """Fetch records with Socrata offset paging and an optional date lower bound."""
    size = settings.page_size if page_size is None else page_size
    cap = settings.max_records if max_records is None else max_records
    since = _validate_date(settings.since_date if since_date is None else since_date)
    if size < 1 or size > 50_000:
        raise ValueError("page_size must be between 1 and 50000")
    if cap is not None and cap < 1:
        raise ValueError("max_records must be at least 1")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", settings.date_column):
        raise ValueError("date_column must be a plain Socrata field name")

    endpoint = (
        f"https://{settings.socrata_domain}/resource/"
        f"{settings.dataset_id}.json"
    )
    headers = {"Accept": "application/json", "User-Agent": "chicago-building-violations-agent/0.1"}
    if settings.socrata_app_token:
        headers["X-App-Token"] = settings.socrata_app_token

    collected: list[dict[str, Any]] = []
    offset = 0
    while cap is None or len(collected) < cap:
        current_limit = size if cap is None else min(size, cap - len(collected))
        params: dict[str, str | int] = {
            "$limit": current_limit,
            "$offset": offset,
            "$order": (
                f"{settings.date_column} DESC, id DESC"
                if settings.newest_first
                else "id"
            ),
        }
        if since:
            params["$where"] = f"{settings.date_column} >= '{since}T00:00:00.000'"
        url = f"{endpoint}?{urllib.parse.urlencode(params)}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                page = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Socrata request failed with HTTP {exc.code}: {details}") from exc
        if not isinstance(page, list):
            raise RuntimeError("Socrata returned an unexpected response; expected a JSON array")
        if any(not isinstance(row, dict) for row in page):
            raise RuntimeError("Socrata returned a record that was not a JSON object")
        collected.extend(page)
        offset += len(page)
        if len(page) < current_limit:
            break
    return normalize_records(pd.DataFrame(collected))


def ingest_dataset(
    settings: Settings,
    *,
    output_path: Path | str | None = None,
    since_date: str | None = None,
    max_records: int | None = None,
    page_size: int | None = None,
) -> pd.DataFrame:
    records = fetch_socrata_records(
        settings,
        since_date=since_date,
        max_records=max_records,
        page_size=page_size,
    )
    save_records(records, output_path or settings.data_path)
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Chicago building violations from Socrata")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--since-date")
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--page-size", type=int)
    args = parser.parse_args()
    settings = Settings.from_env()
    records = ingest_dataset(
        settings,
        output_path=args.output,
        since_date=args.since_date,
        max_records=args.max_records,
        page_size=args.page_size,
    )
    destination = args.output or settings.data_path
    print(f"Saved {len(records)} records to {destination}")


if __name__ == "__main__":
    main()

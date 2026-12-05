"""Pandas analytics over normalized building violation records."""

from __future__ import annotations

import re

import pandas as pd

from building_violations_agent.data import normalize_records


def _normalize_address(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().casefold())


def property_history(records: pd.DataFrame, property_key: str) -> pd.DataFrame:
    """Return records matching a property ID or exact normalized address."""
    frame = normalize_records(records)
    key = property_key.strip()
    address_match = frame["address"].map(_normalize_address).eq(_normalize_address(key))
    id_match = frame["property_id"].str.casefold().eq(key.casefold())
    return (
        frame.loc[address_match | id_match]
        .sort_values(["violation_date", "record_id"], na_position="last")
        .reset_index(drop=True)
    )


def repeat_offenders(
    records: pd.DataFrame,
    minimum_violations: int = 2,
    limit: int = 100,
) -> pd.DataFrame:
    """Rank properties with repeated violations and retain their source IDs."""
    if minimum_violations < 1:
        raise ValueError("minimum_violations must be at least 1")
    if limit < 1:
        raise ValueError("limit must be at least 1")

    frame = normalize_records(records)
    frame["_property_key"] = frame["property_id"].where(
        frame["property_id"].str.strip().ne(""),
        frame["address"].map(_normalize_address),
    )
    frame = frame.loc[frame["_property_key"].str.strip().ne("")]
    grouped = (
        frame.groupby("_property_key", dropna=False)
        .agg(
            address=("address", "first"),
            violation_count=("record_id", "size"),
            record_ids=("record_id", list),
        )
        .reset_index()
        .rename(columns={"_property_key": "property_key"})
    )
    return (
        grouped.loc[grouped["violation_count"] >= minimum_violations]
        .sort_values(["violation_count", "property_key"], ascending=[False, True])
        .head(limit)
        .reset_index(drop=True)
    )


def violation_trends(records: pd.DataFrame, period: str = "month") -> pd.DataFrame:
    """Count violations by calendar day, week, month, or year."""
    period_formats = {
        "day": "%Y-%m-%d",
        "week": "%G-W%V",
        "month": "%Y-%m",
        "year": "%Y",
    }
    if period not in period_formats:
        raise ValueError("period must be one of: day, week, month, year")

    frame = normalize_records(records)
    dated = frame.loc[frame["violation_date"].notna()].copy()
    dated["period"] = dated["violation_date"].dt.strftime(period_formats[period])
    return (
        dated.groupby("period", as_index=False)
        .agg(violation_count=("record_id", "size"))
        .sort_values("period")
        .reset_index(drop=True)
    )

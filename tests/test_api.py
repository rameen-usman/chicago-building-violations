from __future__ import annotations

import pandas as pd
from fastapi.testclient import TestClient

from building_violations_agent.api import create_app
from building_violations_agent.config import Settings


def test_api_serves_local_analytics_search_and_offline_qa() -> None:
    records = pd.DataFrame(
        [
            {
                "id": "V-1",
                "violation_date": "2024-01-03",
                "violation_description": "No heat in occupied apartments",
                "address": "123 Main St",
                "property_id": "PIN-1",
            },
            {
                "id": "V-2",
                "violation_date": "2024-02-04",
                "violation_description": "Boiler failed to provide heat",
                "address": "123 Main St",
                "property_id": "PIN-1",
            },
        ]
    )
    client = TestClient(create_app(Settings(), records))

    assert client.get("/health").json()["record_count"] == 2
    history = client.get("/analytics/history", params={"property_key": "123 Main St"})
    assert [row["record_id"] for row in history.json()["records"]] == ["V-1", "V-2"]

    search = client.post("/search", json={"query": "boiler heat", "limit": 1})
    assert search.json()["source_record_ids"] == ["V-2"]
    answer = client.post("/ask", json={"query": "What boiler heating issue is described?", "limit": 1})
    assert answer.json()["source_record_ids"] == ["V-2"]
    assert answer.json()["provider"] == "offline"


def test_api_reports_missing_dataset_without_crashing() -> None:
    client = TestClient(create_app(Settings(data_path="/path/that/does/not/exist.csv")))
    assert client.get("/health").json()["dataset_loaded"] is False
    response = client.get("/analytics/repeat-offenders")
    assert response.status_code == 503

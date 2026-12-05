"""Ingest a bounded snapshot and serve the FastAPI application."""

from __future__ import annotations

import os

import uvicorn

from building_violations_agent.api import create_app
from building_violations_agent.config import Settings
from building_violations_agent.ingest import ingest_dataset


def main() -> None:
    settings = Settings.from_env()
    records = ingest_dataset(settings)
    app = create_app(settings, records)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()

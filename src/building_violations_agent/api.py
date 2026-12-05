"""FastAPI application for local Chicago building-violation research."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from building_violations_agent.analytics import property_history, repeat_offenders, violation_trends
from building_violations_agent.classification import classify_violation
from building_violations_agent.config import Settings
from building_violations_agent.data import load_records, normalize_records
from building_violations_agent.qa import answer_question
from building_violations_agent.retrieval import ViolationRetriever


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=50)


class AskRequest(SearchRequest):
    pass


class ClassificationRequest(BaseModel):
    description: str = Field(min_length=1, max_length=10_000)


def create_app(
    settings: Settings | None = None,
    records: pd.DataFrame | None = None,
) -> FastAPI:
    config = settings or Settings.from_env()
    if records is not None:
        dataset = normalize_records(records)
    elif Path(config.data_path).exists():
        dataset = load_records(config.data_path)
    else:
        dataset = normalize_records(pd.DataFrame())
    retriever = ViolationRetriever(
        dataset,
        backend=config.retrieval_backend,
        vector_store_path=config.vector_store_path,
        embedding_model=config.embedding_model,
    )
    app = FastAPI(
        title="Chicago Building Violations Research Agent",
        description="Local analytics and cited retrieval over Chicago's public violation records.",
        version="0.1.0",
    )
    app.state.settings = config
    app.state.records = dataset
    app.state.retriever = retriever

    def require_data() -> None:
        if dataset.empty:
            raise HTTPException(
                status_code=503,
                detail=f"No dataset loaded. Run violations-ingest or configure {config.data_path}.",
            )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "dataset_loaded": not dataset.empty,
            "record_count": len(dataset),
            "retrieval_backend": retriever.backend,
            "claude_configured": bool(config.anthropic_api_key),
        }

    @app.get("/analytics/history")
    def history(property_key: str = Query(min_length=1)) -> dict[str, Any]:
        require_data()
        rows = property_history(dataset, property_key)
        return {"property_key": property_key, "records": rows.to_dict(orient="records")}

    @app.get("/analytics/repeat-offenders")
    def repeat_offender_report(
        minimum_violations: int = Query(default=2, ge=1),
        limit: int = Query(default=20, ge=1, le=500),
    ) -> dict[str, Any]:
        require_data()
        rows = repeat_offenders(dataset, minimum_violations, limit)
        return {"properties": rows.to_dict(orient="records")}

    @app.get("/analytics/trends")
    def trends(period: str = Query(default="month", pattern="^(day|week|month|year)$")) -> dict[str, Any]:
        require_data()
        rows = violation_trends(dataset, period)
        return {"period": period, "counts": rows.to_dict(orient="records")}

    @app.post("/search")
    def search(request: SearchRequest) -> dict[str, Any]:
        require_data()
        results = retriever.search(request.query, request.limit)
        return {
            "results": [result.to_dict() for result in results],
            "source_record_ids": [result.record_id for result in results],
            "backend": retriever.backend,
        }

    @app.post("/ask")
    def ask(request: AskRequest) -> dict[str, Any]:
        require_data()
        evidence = retriever.search(request.query, request.limit)
        answer = answer_question(
            request.query,
            evidence,
            api_key=config.anthropic_api_key,
            model=config.anthropic_model,
        )
        return answer.to_dict()

    @app.post("/classify")
    def classify(request: ClassificationRequest) -> dict[str, str]:
        result = classify_violation(
            request.description,
            api_key=config.anthropic_api_key,
            model=config.anthropic_model,
        )
        return result.to_dict()

    return app


app = create_app()

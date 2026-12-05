"""Keyword and optional Chroma/sentence-transformer retrieval with source IDs."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from building_violations_agent.data import normalize_records


@dataclass(frozen=True)
class SearchResult:
    record_id: str
    score: float
    text: str

    def to_dict(self) -> dict[str, str | float]:
        return asdict(self)


def _tokens(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return ["heat" if token == "heating" else token for token in tokens]


def _record_text(row: pd.Series) -> str:
    parts = []
    for column in ("violation_description", "violation_type", "address"):
        value = row.get(column)
        parts.append("" if pd.isna(value) else str(value))
    return " ".join(part.strip() for part in parts if part and part.strip())


class ViolationRetriever:
    """Search violation text; semantic mode uses optional local model dependencies."""

    def __init__(
        self,
        records: pd.DataFrame,
        *,
        backend: str = "keyword",
        vector_store_path: Path | str = "data/chroma",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    ) -> None:
        if backend not in {"keyword", "semantic", "auto"}:
            raise ValueError("backend must be 'keyword', 'semantic', or 'auto'")
        self.records = normalize_records(records)
        self.documents = []
        seen_ids: set[str] = set()
        for _, row in self.records.iterrows():
            record_id = str(row["record_id"])
            text = _record_text(row)
            if text and record_id not in seen_ids:
                self.documents.append((record_id, text))
                seen_ids.add(record_id)
        self.backend = "keyword"
        self._collection = None
        self._model = None
        if backend in {"semantic", "auto"} and self.documents:
            try:
                self._initialize_semantic(Path(vector_store_path), embedding_model)
            except ImportError:
                if backend == "semantic":
                    raise RuntimeError(
                        "Semantic retrieval requires the 'semantic' extra: "
                        "pip install -e '.[semantic]'"
                    ) from None

    def _initialize_semantic(self, store_path: Path, model_name: str) -> None:
        import chromadb
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name)
        fingerprint = hashlib.sha256(
            f"{model_name}\n"
            + "\n".join(f"{record_id}\0{text}" for record_id, text in self.documents)
        ).hexdigest()[:24]
        client = chromadb.PersistentClient(path=str(store_path))
        collection_name = f"violations_{fingerprint}"
        self._collection = client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        if self._collection.count() not in {0, len(self.documents)}:
            client.delete_collection(collection_name)
            self._collection = client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        if self._collection.count() == 0 and self.documents:
            batch_size = 512
            for start in range(0, len(self.documents), batch_size):
                batch = self.documents[start : start + batch_size]
                embeddings = self._model.encode(
                    [text for _, text in batch],
                    normalize_embeddings=True,
                ).tolist()
                self._collection.add(
                    ids=[record_id for record_id, _ in batch],
                    documents=[text for _, text in batch],
                    embeddings=embeddings,
                )
        self.backend = "semantic"

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if not query.strip() or not self.documents:
            return []
        if self.backend == "semantic":
            return self._semantic_search(query, limit)
        return self._keyword_search(query, limit)

    def _keyword_search(self, query: str, limit: int) -> list[SearchResult]:
        query_terms = set(_tokens(query))
        if not query_terms:
            return []
        tokenized = [(record_id, text, _tokens(text)) for record_id, text in self.documents]
        document_frequency = {
            term: sum(term in set(tokens) for _, _, tokens in tokenized)
            for term in query_terms
        }
        ranked: list[SearchResult] = []
        for record_id, text, tokens in tokenized:
            token_counts: dict[str, int] = {}
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
            score = sum(
                (1 + math.log((len(tokenized) + 1) / (document_frequency[term] + 1)))
                * token_counts.get(term, 0)
                for term in query_terms
            )
            if score > 0:
                ranked.append(SearchResult(record_id=record_id, score=float(score), text=text))
        return sorted(ranked, key=lambda result: (-result.score, result.record_id))[:limit]

    def _semantic_search(self, query: str, limit: int) -> list[SearchResult]:
        assert self._collection is not None and self._model is not None
        matches = self._collection.query(
            query_embeddings=self._model.encode([query], normalize_embeddings=True).tolist(),
            n_results=min(limit, len(self.documents)),
            include=["documents", "distances"],
        )
        ids = matches["ids"][0]
        documents = matches["documents"][0]
        distances = matches["distances"][0]
        return [
            SearchResult(record_id=record_id, score=1.0 - float(distance), text=text)
            for record_id, text, distance in zip(ids, documents, distances)
        ]

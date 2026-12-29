"""Integration tests against a real PostgreSQL + pgvector database (runs in CI)."""

from __future__ import annotations

import os

import pytest

from ragsearch.config import Settings
from ragsearch.embeddings import HashEmbeddingProvider
from ragsearch.llm import ExtractiveLLMProvider
from ragsearch.pipeline import RAGService
from ragsearch.store import PgVectorStore

TEST_DB_URL = os.getenv("TEST_DATABASE_URL")


@pytest.mark.skipif(not TEST_DB_URL, reason="TEST_DATABASE_URL not configured")
async def test_pgvector_end_to_end() -> None:
    assert TEST_DB_URL is not None
    store = PgVectorStore(TEST_DB_URL, embedding_dim=128)
    service = RAGService(
        store=store,
        embedder=HashEmbeddingProvider(dimensions=128),
        llm=ExtractiveLLMProvider(),
        settings=Settings(chunk_size=300, chunk_overlap=40),
    )
    await service.initialize()
    assert await service.ping() is True

    summary = await service.ingest_text(
        title="PostGIS & pgvector Guide",
        content=(
            "PostgreSQL unifies relational transactions, PostGIS spatial geometry, "
            "and pgvector embeddings inside a single ACID database engine."
        ),
        metadata={"tag": "postgres-ci"},
    )
    assert summary.chunk_count >= 1

    res = await service.search(
        "pgvector embeddings ACID database",
        top_k=3,
        metadata_filter={"tag": "postgres-ci"},
    )
    assert len(res.hits) >= 1
    assert res.hits[0].doc_id == summary.doc_id

    qa = await service.ask("What does PostgreSQL unify?", metadata_filter={"tag": "postgres-ci"})
    assert "PostgreSQL" in qa.answer

    assert await service.delete_document(summary.doc_id) is True

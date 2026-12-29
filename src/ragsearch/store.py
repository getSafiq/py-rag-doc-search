"""Vector storage backends: InMemoryVectorStore and PostgreSQL pgvector PgVectorStore."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import psycopg
from psycopg.rows import dict_row

from ragsearch.models import DocumentSummary, SearchHit


@dataclass(slots=True)
class StoredChunk:
    doc_id: str
    title: str
    chunk_index: int
    content: str
    embedding: list[float]
    page: int | None
    metadata: dict[str, Any]


class VectorStore(Protocol):
    """Abstract storage interface implemented by in-memory and pgvector backends."""

    async def initialize(self) -> None: ...
    async def upsert_document(
        self,
        doc_id: str,
        title: str,
        metadata: dict[str, Any],
        chunks: list[StoredChunk],
    ) -> DocumentSummary: ...
    async def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]: ...
    async def list_documents(self) -> list[DocumentSummary]: ...
    async def delete_document(self, doc_id: str) -> bool: ...
    async def ping(self) -> bool: ...


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _matches_filter(metadata: dict[str, Any], flt: dict[str, Any] | None) -> bool:
    if not flt:
        return True
    return all(metadata.get(k) == v for k, v in flt.items())


class InMemoryVectorStore:
    """Fast pure-Python cosine-similarity vector store for local dev and unit tests."""

    def __init__(self) -> None:
        self._docs: dict[str, DocumentSummary] = {}
        self._chunks: dict[str, list[StoredChunk]] = {}

    async def initialize(self) -> None:
        return None

    async def ping(self) -> bool:
        return True

    async def upsert_document(
        self,
        doc_id: str,
        title: str,
        metadata: dict[str, Any],
        chunks: list[StoredChunk],
    ) -> DocumentSummary:
        summary = DocumentSummary(
            doc_id=doc_id,
            title=title,
            chunk_count=len(chunks),
            metadata=metadata,
            created_at=datetime.now(UTC),
        )
        self._docs[doc_id] = summary
        self._chunks[doc_id] = list(chunks)
        return summary

    async def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        scored: list[SearchHit] = []
        for chunk_list in self._chunks.values():
            for ch in chunk_list:
                if not _matches_filter(ch.metadata, metadata_filter):
                    continue
                score = _cosine_similarity(query_embedding, ch.embedding)
                if score >= min_score:
                    scored.append(
                        SearchHit(
                            doc_id=ch.doc_id,
                            title=ch.title,
                            chunk_index=ch.chunk_index,
                            content=ch.content,
                            score=round(score, 6),
                            page=ch.page,
                            metadata=ch.metadata,
                        )
                    )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    async def list_documents(self) -> list[DocumentSummary]:
        return sorted(self._docs.values(), key=lambda d: d.created_at, reverse=True)

    async def delete_document(self, doc_id: str) -> bool:
        if doc_id not in self._docs:
            return False
        self._docs.pop(doc_id, None)
        self._chunks.pop(doc_id, None)
        return True


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in vec) + "]"


class PgVectorStore:
    """PostgreSQL + pgvector cosine-distance vector store."""

    def __init__(self, dsn: str, *, embedding_dim: int = 128) -> None:
        self.dsn = dsn
        self.embedding_dim = embedding_dim

    async def initialize(self) -> None:
        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            await conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS rag_chunks (
                    id BIGSERIAL PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES rag_documents(doc_id) ON DELETE CASCADE,
                    chunk_index INT NOT NULL,
                    page INT NULL,
                    content TEXT NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding vector({self.embedding_dim}) NOT NULL
                )
                """
            )
            await conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_id
                ON rag_chunks (doc_id)
                """
            )

    async def ping(self) -> bool:
        async with await psycopg.AsyncConnection.connect(self.dsn) as conn:
            cur = await conn.execute("SELECT 1")
            row = await cur.fetchone()
            return row is not None and row[0] == 1

    async def upsert_document(
        self,
        doc_id: str,
        title: str,
        metadata: dict[str, Any],
        chunks: list[StoredChunk],
    ) -> DocumentSummary:
        meta_json = json.dumps(metadata)
        async with (
            await psycopg.AsyncConnection.connect(self.dsn, row_factory=dict_row) as conn,
            conn.transaction(),
        ):
            cur = await conn.execute(
                """
                    INSERT INTO rag_documents (doc_id, title, metadata)
                    VALUES (%s, %s, %s::jsonb)
                    ON CONFLICT (doc_id) DO UPDATE
                      SET title = EXCLUDED.title, metadata = EXCLUDED.metadata
                    RETURNING created_at
                    """,
                (doc_id, title, meta_json),
            )
            row = await cur.fetchone()
            created_at = row["created_at"] if row else datetime.now(UTC)

            await conn.execute("DELETE FROM rag_chunks WHERE doc_id = %s", (doc_id,))
            for ch in chunks:
                await conn.execute(
                    """
                        INSERT INTO rag_chunks (
                            doc_id, chunk_index, page, content, metadata, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector)
                        """,
                    (
                        doc_id,
                        ch.chunk_index,
                        ch.page,
                        ch.content,
                        json.dumps(ch.metadata),
                        _vec_literal(ch.embedding),
                    ),
                )
        return DocumentSummary(
            doc_id=doc_id,
            title=title,
            chunk_count=len(chunks),
            metadata=metadata,
            created_at=created_at,
        )

    async def search(
        self,
        query_embedding: list[float],
        *,
        top_k: int = 5,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        vec = _vec_literal(query_embedding)
        filter_json = json.dumps(metadata_filter or {})
        async with await psycopg.AsyncConnection.connect(self.dsn, row_factory=dict_row) as conn:
            cur = await conn.execute(
                """
                SELECT
                    c.doc_id,
                    d.title,
                    c.chunk_index,
                    c.page,
                    c.content,
                    c.metadata,
                    1 - (c.embedding <=> %s::vector) AS score
                FROM rag_chunks c
                JOIN rag_documents d ON d.doc_id = c.doc_id
                WHERE c.metadata @> %s::jsonb
                  AND (1 - (c.embedding <=> %s::vector)) >= %s
                ORDER BY c.embedding <=> %s::vector ASC
                LIMIT %s
                """,
                (vec, filter_json, vec, min_score, vec, top_k),
            )
            rows = await cur.fetchall()
        return [
            SearchHit(
                doc_id=r["doc_id"],
                title=r["title"],
                chunk_index=r["chunk_index"],
                content=r["content"],
                score=round(float(r["score"]), 6),
                page=r["page"],
                metadata=dict(r["metadata"] or {}),
            )
            for r in rows
        ]

    async def list_documents(self) -> list[DocumentSummary]:
        async with await psycopg.AsyncConnection.connect(self.dsn, row_factory=dict_row) as conn:
            cur = await conn.execute(
                """
                SELECT d.doc_id, d.title, d.metadata, d.created_at, COUNT(c.id) AS chunk_count
                FROM rag_documents d
                LEFT JOIN rag_chunks c ON c.doc_id = d.doc_id
                GROUP BY d.doc_id, d.title, d.metadata, d.created_at
                ORDER BY d.created_at DESC
                """
            )
            rows = await cur.fetchall()
        return [
            DocumentSummary(
                doc_id=r["doc_id"],
                title=r["title"],
                chunk_count=int(r["chunk_count"]),
                metadata=dict(r["metadata"] or {}),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    async def delete_document(self, doc_id: str) -> bool:
        async with await psycopg.AsyncConnection.connect(self.dsn, autocommit=True) as conn:
            cur = await conn.execute("DELETE FROM rag_documents WHERE doc_id = %s", (doc_id,))
            return cur.rowcount > 0

"""Core RAG ingestion, semantic search, and grounded QA service."""

from __future__ import annotations

import logging
from typing import Any
from uuid import uuid4

from ragsearch.chunker import TextChunk, chunk_markdown, chunk_text
from ragsearch.config import Settings
from ragsearch.embeddings import EmbeddingProvider, HashEmbeddingProvider, OpenAIEmbeddingProvider
from ragsearch.llm import (
    ExtractiveLLMProvider,
    LLMProvider,
    OpenAILLMProvider,
    RetrievedContext,
)
from ragsearch.models import AskResponse, DocumentSummary, SearchResponse
from ragsearch.pdf_parser import extract_pdf_pages
from ragsearch.store import InMemoryVectorStore, PgVectorStore, StoredChunk, VectorStore

logger = logging.getLogger(__name__)


class RAGService:
    """Orchestrates document ingestion, embedding, vector search, and answer generation."""

    def __init__(
        self,
        store: VectorStore,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        settings: Settings | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.settings = settings or Settings()

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGService:
        if settings.embedding_provider == "openai":
            embedder: EmbeddingProvider = OpenAIEmbeddingProvider(
                api_key=settings.openai_api_key or "",
                model=settings.openai_embed_model,
                base_url=settings.openai_base_url,
                dimensions=settings.embedding_dim,
            )
        else:
            embedder = HashEmbeddingProvider(dimensions=settings.embedding_dim)

        if settings.llm_provider == "openai":
            llm: LLMProvider = OpenAILLMProvider(
                api_key=settings.openai_api_key or "",
                model=settings.openai_chat_model,
                base_url=settings.openai_base_url,
            )
        else:
            llm = ExtractiveLLMProvider()

        if settings.database_url:
            store: VectorStore = PgVectorStore(
                settings.database_url, embedding_dim=embedder.dimensions
            )
        else:
            store = InMemoryVectorStore()

        return cls(store=store, embedder=embedder, llm=llm, settings=settings)

    async def initialize(self) -> None:
        await self.store.initialize()

    async def ingest_text(
        self,
        *,
        title: str,
        content: str,
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> DocumentSummary:
        chunks = chunk_markdown(
            content,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        return await self._store_chunks(
            doc_id=doc_id or uuid4().hex,
            title=title,
            metadata=metadata or {},
            chunks=chunks,
        )

    async def ingest_pdf(
        self,
        *,
        title: str,
        pdf_bytes: bytes,
        metadata: dict[str, Any] | None = None,
        doc_id: str | None = None,
    ) -> DocumentSummary:
        pages = extract_pdf_pages(pdf_bytes)
        all_chunks: list[TextChunk] = []
        next_idx = 0
        for page in pages:
            page_chunks = chunk_text(
                page.text,
                chunk_size=self.settings.chunk_size,
                chunk_overlap=self.settings.chunk_overlap,
                page=page.page_number,
                start_index=next_idx,
            )
            all_chunks.extend(page_chunks)
            next_idx += len(page_chunks)

        meta = dict(metadata or {})
        meta.setdefault("source_type", "pdf")
        meta["page_count"] = len(pages)
        return await self._store_chunks(
            doc_id=doc_id or uuid4().hex,
            title=title,
            metadata=meta,
            chunks=all_chunks,
        )

    async def _store_chunks(
        self,
        *,
        doc_id: str,
        title: str,
        metadata: dict[str, Any],
        chunks: list[TextChunk],
    ) -> DocumentSummary:
        if not chunks:
            raise ValueError("No indexable text chunks could be extracted from the document")
        vectors = await self.embedder.embed([c.content for c in chunks])
        stored = [
            StoredChunk(
                doc_id=doc_id,
                title=title,
                chunk_index=c.index,
                content=c.content,
                embedding=vec,
                page=c.page,
                metadata=(
                    {**metadata, "heading_path": list(c.heading_path)}
                    if c.heading_path
                    else metadata
                ),
            )
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        summary = await self.store.upsert_document(doc_id, title, metadata, stored)
        logger.info("Indexed document %s (%d chunks)", doc_id, len(stored))
        return summary

    async def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> SearchResponse:
        q_vec = (await self.embedder.embed([query]))[0]
        hits = await self.store.search(
            q_vec,
            top_k=top_k or self.settings.default_top_k,
            min_score=min_score,
            metadata_filter=metadata_filter,
        )
        return SearchResponse(query=query, hits=hits)

    async def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        min_score: float = 0.0,
        metadata_filter: dict[str, Any] | None = None,
    ) -> AskResponse:
        search_res = await self.search(
            question,
            top_k=top_k or self.settings.default_top_k,
            min_score=min_score,
            metadata_filter=metadata_filter,
        )
        contexts = [
            RetrievedContext(
                doc_id=h.doc_id,
                title=h.title,
                chunk_index=h.chunk_index,
                content=h.content,
                score=h.score,
                page=h.page,
            )
            for h in search_res.hits
        ]
        answer = await self.llm.generate_answer(question, contexts)
        return AskResponse(
            question=question,
            answer=answer,
            provider=self.llm.provider_name,
            sources=search_res.hits,
        )

    async def list_documents(self) -> list[DocumentSummary]:
        return await self.store.list_documents()

    async def delete_document(self, doc_id: str) -> bool:
        return await self.store.delete_document(doc_id)

    async def ping(self) -> bool:
        return await self.store.ping()

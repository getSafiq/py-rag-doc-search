"""FastAPI application for document ingestion, semantic search, and RAG Q&A."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from ragsearch.config import Settings
from ragsearch.logging_config import configure_logging
from ragsearch.models import (
    AskRequest,
    AskResponse,
    DocumentSummary,
    IngestTextRequest,
    SearchRequest,
    SearchResponse,
)
from ragsearch.pipeline import RAGService


def create_app(service: RAGService | None = None) -> FastAPI:
    settings = Settings()
    configure_logging(settings.log_level)
    rag = service or RAGService.from_settings(settings)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):  # type: ignore[no-untyped-def]
        await rag.initialize()
        yield

    app = FastAPI(
        title="py-rag-doc-search",
        version="0.1.0",
        description="Retrieval-augmented document search API with pgvector and pluggable LLMs.",
        lifespan=lifespan,
    )

    @app.get("/health", tags=["system"])
    async def health() -> dict[str, str]:
        if not await rag.ping():
            raise HTTPException(status_code=503, detail="Vector store unavailable")
        return {"status": "ok", "llm_provider": rag.llm.provider_name}

    @app.post(
        "/api/v1/documents",
        response_model=DocumentSummary,
        status_code=201,
        tags=["documents"],
    )
    async def ingest_text(payload: IngestTextRequest) -> DocumentSummary:
        try:
            return await rag.ingest_text(
                title=payload.title,
                content=payload.content,
                metadata=payload.metadata,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post(
        "/api/v1/documents/pdf",
        response_model=DocumentSummary,
        status_code=201,
        tags=["documents"],
    )
    async def ingest_pdf(
        file: UploadFile = File(...),
        title: str | None = Form(default=None),
        metadata_json: str = Form(default="{}"),
    ) -> DocumentSummary:
        try:
            metadata = json.loads(metadata_json)
            if not isinstance(metadata, dict):
                raise ValueError("metadata_json must decode to a JSON object")
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid metadata_json: {exc}") from exc

        raw = await file.read()
        doc_title = title or file.filename or "uploaded.pdf"
        try:
            return await rag.ingest_pdf(title=doc_title, pdf_bytes=raw, metadata=metadata)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/documents", response_model=list[DocumentSummary], tags=["documents"])
    async def list_documents() -> list[DocumentSummary]:
        return await rag.list_documents()

    @app.delete("/api/v1/documents/{doc_id}", tags=["documents"])
    async def delete_document(doc_id: str) -> dict[str, str]:
        deleted = await rag.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Document not found")
        return {"deleted": doc_id}

    @app.post("/api/v1/search", response_model=SearchResponse, tags=["retrieval"])
    async def search_documents(payload: SearchRequest) -> SearchResponse:
        return await rag.search(
            payload.query,
            top_k=payload.top_k,
            min_score=payload.min_score,
            metadata_filter=payload.metadata_filter,
        )

    @app.post("/api/v1/ask", response_model=AskResponse, tags=["retrieval"])
    async def ask_question(payload: AskRequest) -> AskResponse:
        return await rag.ask(
            payload.question,
            top_k=payload.top_k,
            min_score=payload.min_score,
            metadata_filter=payload.metadata_filter,
        )

    return app


app = create_app()

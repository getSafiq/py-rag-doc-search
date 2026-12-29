"""End-to-end tests for PDF ingestion, metadata filtering, search, and FastAPI endpoints."""

from __future__ import annotations

import httpx

from ragsearch.api import create_app
from ragsearch.config import Settings
from ragsearch.embeddings import HashEmbeddingProvider
from ragsearch.llm import ExtractiveLLMProvider
from ragsearch.pipeline import RAGService
from ragsearch.store import InMemoryVectorStore


def _build_minimal_pdf(text: str) -> bytes:
    """Build a valid single-page PDF containing the given ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        (
            b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
        ),
        (
            f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode("latin-1")
            + stream
            + b"\nendstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for off in offsets:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
        ).encode("latin-1")
    )
    return bytes(out)


def _make_service() -> RAGService:
    return RAGService(
        store=InMemoryVectorStore(),
        embedder=HashEmbeddingProvider(dimensions=128),
        llm=ExtractiveLLMProvider(),
        settings=Settings(chunk_size=300, chunk_overlap=40),
    )


async def test_api_text_pdf_search_and_ask() -> None:
    app = create_app(_make_service())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_doc1 = await client.post(
            "/api/v1/documents",
            json={
                "title": "Database Handbook",
                "content": (
                    "PostgreSQL with pgvector supports fast cosine similarity search. "
                    "HNSW indexes accelerate nearest-neighbor retrieval at scale."
                ),
                "metadata": {"department": "engineering"},
            },
        )
        assert r_doc1.status_code == 201
        doc1 = r_doc1.json()
        assert doc1["chunk_count"] >= 1

        pdf_bytes = _build_minimal_pdf("Kubernetes autoscaling uses HPA metrics for pods.")
        r_pdf = await client.post(
            "/api/v1/documents/pdf",
            files={"file": ("k8s.pdf", pdf_bytes, "application/pdf")},
            data={"title": "K8s Ops", "metadata_json": '{"department": "devops"}'},
        )
        assert r_pdf.status_code == 201
        assert r_pdf.json()["metadata"]["page_count"] == 1

        r_search = await client.post(
            "/api/v1/search",
            json={
                "query": "pgvector cosine similarity PostgreSQL",
                "top_k": 3,
                "metadata_filter": {"department": "engineering"},
            },
        )
        assert r_search.status_code == 200
        hits = r_search.json()["hits"]
        assert len(hits) >= 1
        assert hits[0]["title"] == "Database Handbook"

        r_ask = await client.post(
            "/api/v1/ask",
            json={"question": "How does Kubernetes autoscaling work?", "top_k": 3},
        )
        assert r_ask.status_code == 200
        body = r_ask.json()
        assert "HPA" in body["answer"] or "Kubernetes" in body["answer"]
        assert len(body["sources"]) >= 1

        r_list = await client.get("/api/v1/documents")
        assert r_list.status_code == 200
        assert len(r_list.json()) == 2

        r_del = await client.delete(f"/api/v1/documents/{doc1['doc_id']}")
        assert r_del.status_code == 200
        assert len((await client.get("/api/v1/documents")).json()) == 1


async def test_api_markdown_search_returns_heading_path() -> None:
    app = create_app(_make_service())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/documents",
            json={
                "title": "Operations Runbook",
                "content": (
                    "# Operations\n\nOverview.\n\n"
                    "## Database\n\nRestore the latest backup.\n\n"
                    "## Network\n\nRestart the proxy."
                ),
                "metadata": {"department": "engineering", "heading_path": ["supplied"]},
            },
        )
        assert response.status_code == 201
        assert response.json()["metadata"] == {
            "department": "engineering",
            "heading_path": ["supplied"],
        }

        response = await client.post(
            "/api/v1/search",
            json={
                "query": "database backup restore",
                "metadata_filter": {
                    "department": "engineering",
                    "heading_path": ["Operations", "Database"],
                },
            },
        )
        assert response.status_code == 200
        hits = response.json()["hits"]
        assert len(hits) == 1
        assert hits[0]["metadata"] == {
            "department": "engineering",
            "heading_path": ["Operations", "Database"],
        }
        assert "Restore the latest backup" in hits[0]["content"]
        assert "Restart the proxy" not in hits[0]["content"]

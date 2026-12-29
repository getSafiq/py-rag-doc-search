"""Unit tests for sentence-aware text chunking."""

from __future__ import annotations

import pytest

from ragsearch.chunker import chunk_text


def test_chunk_text_splits_with_overlap() -> None:
    text = (
        "PostgreSQL is an advanced relational database. "
        "The pgvector extension adds vector similarity search directly inside Postgres. "
        "FastAPI enables high-performance async APIs in Python. "
        "Combining them creates a clean retrieval-augmented generation architecture."
    )
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=25, page=2)
    assert len(chunks) >= 2
    assert all(c.page == 2 for c in chunks)
    assert chunks[0].index == 0
    assert chunks[1].index == 1


def test_chunk_text_empty_and_validation() -> None:
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=50, chunk_overlap=50)

"""Unit tests for sentence-aware text chunking."""

from __future__ import annotations

import pytest

from ragsearch.chunker import chunk_markdown, chunk_text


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


def test_chunk_markdown_preserves_nested_heading_paths() -> None:
    text = (
        "Introduction.\n\n"
        "# Runbook\n\nOverview.\n\n"
        "## Database ##\n\n" + "Back up the database. " * 12 + "\n\n"
        "### Recovery\n\nRestore from backup.\n\n"
        "## Network\n\nRestart the proxy.\n\n"
        "# Appendix\n\nReference notes."
    )
    chunks = chunk_markdown(text, chunk_size=100, chunk_overlap=15)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].heading_path == ()
    assert chunks[1].heading_path == ("Runbook",)
    db_chunks = [c for c in chunks if c.heading_path == ("Runbook", "Database")]
    assert len(db_chunks) > 1
    assert all("Restart the proxy" not in c.content for c in db_chunks)
    assert any(c.heading_path == ("Runbook", "Database", "Recovery") for c in chunks)
    network = next(c for c in chunks if c.heading_path == ("Runbook", "Network"))
    assert "Restore from backup" not in network.content
    assert network.start_char >= text.index("## Network")
    assert chunks[-1].heading_path == ("Appendix",)


def test_chunk_markdown_ignores_fenced_code_headings() -> None:
    text = (
        "# Setup\n\n```python\n# sample comment\n```\n"
        "~~~md\n## literal heading\n~~~\n\n## Next\n\nContinue."
    )
    chunks = chunk_markdown(text)
    assert [c.heading_path for c in chunks] == [("Setup",), ("Setup", "Next")]
    assert "# sample comment" in chunks[0].content
    assert "## literal heading" in chunks[0].content


def test_chunk_markdown_plain_text_and_validation() -> None:
    text = "Plain text. Another sentence.\n\nMore text."
    assert chunk_markdown(text, chunk_size=30, chunk_overlap=5) == chunk_text(
        text, chunk_size=30, chunk_overlap=5
    )
    assert chunk_markdown("  ") == []
    with pytest.raises(ValueError):
        chunk_markdown("", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_markdown("# Heading", chunk_size=50, chunk_overlap=50)

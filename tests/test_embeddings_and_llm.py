"""Tests for deterministic local hash embeddings and extractive LLM provider."""

from __future__ import annotations

import math

from ragsearch.embeddings import HashEmbeddingProvider
from ragsearch.llm import ExtractiveLLMProvider, RetrievedContext


async def test_hash_embeddings_deterministic_and_normalized() -> None:
    provider = HashEmbeddingProvider(dimensions=128)
    v1, v2, v3 = await provider.embed(
        [
            "pgvector cosine similarity search in PostgreSQL",
            "pgvector cosine similarity search in PostgreSQL",
            "banana smoothie recipe with strawberries",
        ]
    )
    assert v1 == v2
    assert len(v1) == 128
    assert math.isclose(math.sqrt(sum(x * x for x in v1)), 1.0, rel_tol=1e-5)

    sim_same = sum(a * b for a, b in zip(v1, v2, strict=True))
    sim_diff = sum(a * b for a, b in zip(v1, v3, strict=True))
    assert sim_same > sim_diff


async def test_extractive_llm_cites_sources() -> None:
    llm = ExtractiveLLMProvider()
    contexts = [
        RetrievedContext(
            doc_id="d1",
            title="Architecture Guide",
            chunk_index=0,
            content="Pgvector stores embeddings in Postgres. FastAPI serves the search API.",
            score=0.88,
        )
    ]
    ans = await llm.generate_answer("How are embeddings stored?", contexts)
    assert "Pgvector" in ans
    assert "[Architecture Guide#0]" in ans

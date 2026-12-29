"""Retrieval-augmented document search API with pgvector and pluggable backends."""

from ragsearch.chunker import TextChunk, chunk_text
from ragsearch.config import Settings
from ragsearch.embeddings import EmbeddingProvider, HashEmbeddingProvider, OpenAIEmbeddingProvider
from ragsearch.llm import ExtractiveLLMProvider, LLMProvider, OpenAILLMProvider
from ragsearch.pipeline import RAGService
from ragsearch.store import InMemoryVectorStore, PgVectorStore, VectorStore

__all__ = [
    "EmbeddingProvider",
    "ExtractiveLLMProvider",
    "HashEmbeddingProvider",
    "InMemoryVectorStore",
    "LLMProvider",
    "OpenAIEmbeddingProvider",
    "OpenAILLMProvider",
    "PgVectorStore",
    "RAGService",
    "Settings",
    "TextChunk",
    "VectorStore",
    "chunk_text",
]

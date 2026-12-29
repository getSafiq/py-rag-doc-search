"""Environment-driven settings for py-rag-doc-search."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from environment variables prefixed with RAG_."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str | None = Field(
        default=None,
        description="PostgreSQL DSN with pgvector enabled; falls back to in-memory store if unset.",
    )
    embedding_provider: str = Field(default="hash", description="hash | openai")
    embedding_dim: int = Field(default=128, ge=16, le=4096)
    llm_provider: str = Field(default="extractive", description="extractive | openai")
    openai_api_key: str | None = Field(default=None)
    openai_base_url: str = Field(default="https://api.openai.com/v1")
    openai_embed_model: str = Field(default="text-embedding-3-small")
    openai_chat_model: str = Field(default="gpt-4o-mini")
    chunk_size: int = Field(default=500, ge=50, le=8000)
    chunk_overlap: int = Field(default=80, ge=0, le=2000)
    default_top_k: int = Field(default=5, ge=1, le=50)
    log_level: str = Field(default="INFO")

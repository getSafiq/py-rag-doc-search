# py-rag-doc-search

[![CI](https://github.com/getSafiq/py-rag-doc-search/actions/workflows/ci.yml/badge.svg)](https://github.com/getSafiq/py-rag-doc-search/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-3776AB.svg)](https://www.python.org/downloads/)

A production-oriented **Retrieval-Augmented Generation (RAG) document search API** built with **FastAPI**, **PostgreSQL + pgvector**, **pypdf**, and **pluggable embedding & LLM backends**—shipping with a deterministic local default so development, demos, and CI run reliably with zero external API keys.

---

## Why / Benefits

- **Zero-key local & CI workflow**: Ships with `HashEmbeddingProvider` (L2-normalized unigram/bigram feature hashing) and `ExtractiveLLMProvider` (cited extractive synthesis), so you can run the full ingestion -> search -> Q&A pipeline offline and in CI with deterministic results.
- **Swap providers via environment variables**: Flip `RAG_EMBEDDING_PROVIDER=openai` and `RAG_LLM_PROVIDER=openai` (or any OpenAI-compatible endpoint like vLLM/Ollama/LiteLLM) without changing application code.
- **PostgreSQL-native vector storage**: Stores document metadata, JSONB filters, and `vector(N)` embeddings inside PostgreSQL (`pgvector`) with cosine distance (`<=>`), eliminating the operational burden of a separate vector database.
- **Clean ingestion pipeline**: Handles both JSON text/Markdown payloads and multipart PDF uploads with sentence-aware overlapping chunking and page-number tracking.

## Real-World Use Cases

- **Internal engineering & compliance knowledge bases**: Index PDFs, runbooks, SOPs, and architecture docs with department/team metadata filters and cited answers.
- **Customer support copilots**: Retrieve relevant policy excerpts from product manuals and return grounded answers with `[title#chunk]` citations.
- **Legal, contract & financial document review**: Upload multi-page PDF agreements and run semantic search scoped by client or contract type.
- **Enterprise AI prototyping**: Stand up a complete RAG backend in minutes with Docker Compose and swap in hosted or self-hosted LLMs when moving to production.

## Who It's For

- Backend and AI engineers building RAG services on FastAPI and PostgreSQL.
- Teams that want clean Protocol-based abstractions (`VectorStore`, `EmbeddingProvider`, `LLMProvider`) that are easy to test, benchmark, and extend.
- Open-source contributors interested in hybrid search, reranking, and document parsers.

---

## Features

- **PDF & text ingestion** via `pypdf` and sentence-aware overlapping chunking (`chunk_size`, `chunk_overlap`)
- **Markdown section-aware ingestion** for ATX headings (`#`–`######`); search hits include a chunk-level `metadata.heading_path` array, such as `["Runbook", "Database"]`. Text lines matching ATX heading syntax are detected automatically outside fenced code blocks. For headed chunks the derived path takes precedence over a user-supplied `heading_path` key, without changing document metadata. Text without headings and PDF chunking remain unchanged.
- **Dual vector stores**: `PgVectorStore` (PostgreSQL + `pgvector` cosine distance + JSONB `@>` metadata filtering) and `InMemoryVectorStore`
- **Pluggable embeddings**: `HashEmbeddingProvider` (deterministic local default) and `OpenAIEmbeddingProvider`
- **Pluggable LLMs**: `ExtractiveLLMProvider` (deterministic local cited answers) and `OpenAILLMProvider`
- **FastAPI REST API** with OpenAPI docs, health checks, document listing/deletion, semantic search, and grounded Q&A
- **Structured JSON logging** and Pydantic v2 validation

## Architecture

```mermaid
flowchart LR
    Upload["PDF / Text Upload"] --> Parser["pypdf Extractor"]
    Parser --> Chunker["Sentence-Aware Chunker\n(size + overlap)"]
    Chunker --> Embedder["EmbeddingProvider\n(Hash Local | OpenAI)"]
    Embedder --> Store[("VectorStore\nPostgreSQL pgvector | InMemory")]
    Query["User Search / Ask"] --> Embedder
    Store -->|Top-K Cosine Hits + Metadata Filter| LLM["LLMProvider\n(Extractive Local | OpenAI)"]
    LLM --> Response["Grounded Answer + Citations"]
```

## Tech Stack

- **Python 3.11+**, **FastAPI**, **Uvicorn**, **Pydantic v2**
- **PostgreSQL 16 + pgvector** via `psycopg[binary]` (async)
- **pypdf** for PDF text extraction, **httpx** for async LLM/embedding calls
- **pytest**, **pytest-asyncio**, **Ruff**, **Docker Compose**

---

## Quick Start

### Local Development (No Postgres or API Keys Required)

```bash
git clone https://github.com/getSafiq/py-rag-doc-search.git
cd py-rag-doc-search
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

uvicorn ragsearch.api:app --reload --port 8000
```

### Docker Compose (FastAPI + PostgreSQL 16 with pgvector)

```bash
docker compose up --build
```

Visit `http://localhost:8000/docs` for interactive Swagger documentation.

---

## API Reference

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| `GET` | `/health` | Verify vector store connectivity and active LLM provider |
| `POST` | `/api/v1/documents` | Ingest plain text or Markdown with JSON metadata |
| `POST` | `/api/v1/documents/pdf` | Upload a PDF file (`multipart/form-data`) with optional `title` & `metadata_json` |
| `GET` | `/api/v1/documents` | List indexed documents and chunk counts |
| `DELETE` | `/api/v1/documents/{doc_id}` | Delete a document and cascade-remove its chunks |
| `POST` | `/api/v1/search` | Semantic cosine similarity search with optional `metadata_filter` and `min_score` |
| `POST` | `/api/v1/ask` | Retrieve top-K chunks and return a grounded answer with inline citations |

### Example Request

```bash
curl -X POST http://localhost:8000/api/v1/documents \
  -H "Content-Type: application/json" \
  -d '{"title": "pgvector Notes", "content": "pgvector enables vector similarity search in PostgreSQL.", "metadata": {"team": "data"}}'

curl -X POST http://localhost:8000/api/v1/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What does pgvector enable?", "top_k": 3}'
```

---

## Configuration

| Variable | Default | Description |
| -------- | ------- | ----------- |
| `RAG_DATABASE_URL` | *(unset -> InMemory)* | PostgreSQL DSN with `pgvector` enabled |
| `RAG_EMBEDDING_PROVIDER` | `hash` | `hash` (local deterministic) or `openai` |
| `RAG_EMBEDDING_DIM` | `128` | Embedding vector dimension (`1536` for `text-embedding-3-small`) |
| `RAG_LLM_PROVIDER` | `extractive` | `extractive` (local deterministic) or `openai` |
| `RAG_OPENAI_API_KEY` | *(unset)* | API key when using `openai` providers |
| `RAG_OPENAI_BASE_URL` | `https://api.openai.com/v1` | Base URL (works with Ollama/vLLM/OpenAI-compatible APIs) |
| `RAG_CHUNK_SIZE` | `500` | Target chunk length in characters |
| `RAG_CHUNK_OVERLAP` | `80` | Overlap between consecutive chunks |

---

## Testing

```bash
# Run unit & API tests locally (no external services required)
pytest -v

# Run full suite including pgvector integration tests
TEST_DATABASE_URL=postgresql://rag:ragpassword@localhost:5432/ragdb pytest -v
```

## Project Structure

```text
py-rag-doc-search/
├── src/ragsearch/
│   ├── api.py            # FastAPI endpoints & lifespan initialization
│   ├── chunker.py        # Sentence-aware overlapping text chunker
│   ├── config.py         # Environment settings
│   ├── embeddings.py     # HashEmbeddingProvider & OpenAIEmbeddingProvider
│   ├── llm.py            # ExtractiveLLMProvider & OpenAILLMProvider
│   ├── logging_config.py # Structured JSON logging
│   ├── models.py         # Pydantic v2 API models
│   ├── pdf_parser.py     # pypdf page text extractor
│   ├── pipeline.py       # RAGService orchestration
│   └── store.py          # InMemoryVectorStore & PgVectorStore
├── tests/                # Unit, API, PDF, and pgvector integration tests
├── Dockerfile
├── docker-compose.yml
└── pyproject.toml
```

## Roadmap

- Hybrid BM25 + pgvector Reciprocal Rank Fusion (RRF) retrieval
- Optional `sentence-transformers` local neural embedding provider
- Streaming Server-Sent Events (SSE) for `/api/v1/ask`
- DOCX and HTML ingestion parsers

---

## Contributing

Contributions are warmly welcome! Check out [CONTRIBUTING.md](CONTRIBUTING.md) and browse [`good first issue`](https://github.com/getSafiq/py-rag-doc-search/labels/good%20first%20issue) to get started.

## License

MIT License — see [LICENSE](LICENSE).

## Author

**MD. Safiqul Islam Sumon** — Senior Software Developer (Dhaka, Bangladesh)
- GitHub: [github.com/getSafiq](https://github.com/getSafiq)
- LinkedIn: [linkedin.com/in/safiqul-islam-sumon](https://www.linkedin.com/in/safiqul-islam-sumon/)

"""Pluggable LLM backends for grounded RAG answer synthesis."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import httpx

_WORD_RE = re.compile(r"[a-z0-9]+")


@dataclass(slots=True, frozen=True)
class RetrievedContext:
    doc_id: str
    title: str
    chunk_index: int
    content: str
    score: float
    page: int | None = None


class LLMProvider(Protocol):
    """Protocol implemented by all answer generation backends."""

    @property
    def provider_name(self) -> str: ...

    async def generate_answer(self, question: str, contexts: list[RetrievedContext]) -> str: ...


class ExtractiveLLMProvider:
    """Deterministic local grounded synthesizer requiring no external API keys.

    Selects the highest-overlap sentences across retrieved chunks and formats a
    concise answer with inline citations.
    """

    @property
    def provider_name(self) -> str:
        return "extractive-local"

    async def generate_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        if not contexts:
            return "No relevant context was found in the indexed documents."

        q_terms = set(_WORD_RE.findall(question.lower()))
        scored_sentences: list[tuple[float, str]] = []

        for ctx in contexts:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ctx.content) if s.strip()]
            cite = f"[{ctx.title}#{ctx.chunk_index}]"
            for sent in sentences:
                s_terms = set(_WORD_RE.findall(sent.lower()))
                overlap = len(q_terms & s_terms) / max(len(q_terms), 1)
                combined = overlap * 0.65 + max(ctx.score, 0.0) * 0.35
                scored_sentences.append((combined, f"{sent} {cite}"))

        scored_sentences.sort(key=lambda pair: pair[0], reverse=True)
        selected = [s for _, s in scored_sentences[:3]]
        return " ".join(selected)


class OpenAILLMProvider:
    """OpenAI-compatible chat completions provider for grounded RAG answers."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        timeout: float = 45.0,
    ) -> None:
        if not api_key:
            raise ValueError("OPENAI API key is required for OpenAILLMProvider")
        self._api_key = api_key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout

    @property
    def provider_name(self) -> str:
        return f"openai:{self._model}"

    async def generate_answer(self, question: str, contexts: list[RetrievedContext]) -> str:
        if not contexts:
            return "No relevant context was found in the indexed documents."
        context_block = "\n\n".join(
            f"[{c.title}#{c.chunk_index}] (score={c.score:.3f}): {c.content}" for c in contexts
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user question strictly using the provided context excerpts. "
                    "Cite sources inline using [title#chunk_index]. If the context does not "
                    "contain the answer, state that clearly."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion: {question}",
            },
        ]
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model, "messages": messages, "temperature": 0.1},
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()

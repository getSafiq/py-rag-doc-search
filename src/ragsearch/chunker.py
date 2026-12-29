"""Sentence-aware text chunker with configurable size and overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(slots=True, frozen=True)
class TextChunk:
    index: int
    content: str
    start_char: int
    end_char: int
    page: int | None = None


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")


def chunk_text(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
    page: int | None = None,
    start_index: int = 0,
) -> list[TextChunk]:
    """Split text into overlapping chunks preferring sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")

    cleaned = text.strip()
    if not cleaned:
        return []

    units = [u.strip() for u in _SENTENCE_SPLIT.split(cleaned) if u.strip()]
    chunks: list[TextChunk] = []
    buffer = ""
    cursor = 0
    idx = start_index

    def flush(buf: str, start_pos: int) -> None:
        nonlocal idx
        chunks.append(
            TextChunk(
                index=idx,
                content=buf,
                start_char=start_pos,
                end_char=start_pos + len(buf),
                page=page,
            )
        )
        idx += 1

    buf_start = 0
    for unit in units:
        if len(unit) > chunk_size:
            if buffer:
                flush(buffer, buf_start)
                buffer = ""
            # Hard-split very long sentence/paragraph with overlap
            step = chunk_size - chunk_overlap
            for pos in range(0, len(unit), step):
                piece = unit[pos : pos + chunk_size].strip()
                if piece:
                    flush(piece, cursor + pos)
            cursor += len(unit) + 1
            buf_start = cursor
            continue

        candidate = f"{buffer} {unit}".strip() if buffer else unit
        if len(candidate) <= chunk_size:
            if not buffer:
                buf_start = cursor
            buffer = candidate
        else:
            flush(buffer, buf_start)
            overlap_tail = buffer[-chunk_overlap:].strip() if chunk_overlap > 0 else ""
            buffer = f"{overlap_tail} {unit}".strip() if overlap_tail else unit
            buf_start = max(0, cursor - len(overlap_tail))
        cursor += len(unit) + 1

    if buffer:
        flush(buffer, buf_start)

    return chunks

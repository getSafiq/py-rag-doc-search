"""Sentence-aware text chunker with configurable size and overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace


@dataclass(slots=True, frozen=True)
class TextChunk:
    index: int
    content: str
    start_char: int
    end_char: int
    page: int | None = None
    heading_path: tuple[str, ...] = ()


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


_ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.*)$")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_CLOSING_HASHES = re.compile(r"[ \t]+#+[ \t]*$")


def chunk_markdown(
    text: str,
    *,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[TextChunk]:
    """Chunk Markdown by ATX sections, retaining each active heading path.

    Reuse sentence-aware chunking inside sections; overlap never crosses a
    heading boundary. Hash-like text inside fenced code blocks is not a heading.
    Text without headings uses the existing plain-text chunker unchanged.
    """
    # Validate even empty input using the same contract as chunk_text.
    chunk_text("", chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[TextChunk] = []
    headings: list[tuple[int, str]] = []
    section_start = 0
    offset = 0
    fence: str | None = None
    saw_heading = False

    def flush(end: int) -> None:
        section = text[section_start:end]
        if not section.strip():
            return
        # The existing chunker normalizes whitespace. Shift its section-local
        # offsets to the document rather than restarting them at every heading.
        base = section_start + len(section) - len(section.lstrip())
        path = tuple(title for _, title in headings)
        for chunk in chunk_text(
            section,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            start_index=len(chunks),
        ):
            chunks.append(
                replace(
                    chunk,
                    start_char=base + chunk.start_char,
                    end_char=base + chunk.end_char,
                    heading_path=path,
                )
            )

    for line in text.splitlines(keepends=True):
        content = line.rstrip("\r\n")
        delimiter = _FENCE.match(content)
        if fence is not None:
            if (
                delimiter
                and delimiter[1][0] == fence[0]
                and len(delimiter[1]) >= len(fence)
                and not delimiter[2].strip()
            ):
                fence = None
        elif delimiter:
            fence = delimiter[1]
        elif match := _ATX_HEADING.match(content):
            title = _CLOSING_HASHES.sub("", match[2]).strip()
            if title:
                flush(offset)
                level = len(match[1])
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, title))
                section_start = offset
                saw_heading = True
        offset += len(line)

    if not saw_heading:
        return chunk_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    flush(len(text))
    return chunks

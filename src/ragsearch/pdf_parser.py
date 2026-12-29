"""PDF text extraction using pypdf."""

from __future__ import annotations

import io
from dataclasses import dataclass

from pypdf import PdfReader


@dataclass(slots=True, frozen=True)
class PageText:
    page_number: int
    text: str


def extract_pdf_pages(pdf_bytes: bytes) -> list[PageText]:
    """Extract text page-by-page from raw PDF bytes."""
    if not pdf_bytes:
        raise ValueError("PDF payload is empty")
    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[PageText] = []
    for i, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(PageText(page_number=i, text=extracted))
    return pages

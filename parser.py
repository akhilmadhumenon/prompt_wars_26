"""Document parsing: PDF / DOCX / scanned PDF -> List[Clause]."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import List, Optional

from pypdf import PdfReader


@dataclass
class Clause:
    """A single contractual clause with provenance."""

    id: int
    text: str
    page: Optional[int] = None
    heading: Optional[str] = None
    char_start: int = 0
    char_end: int = 0
    metadata: dict = field(default_factory=dict)


def _clean_text(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"[ \t]+", " ", raw)
    raw = re.sub(r"\n{3,}", "\n\n", raw)
    return raw.strip()


def extract_text_pdf(data: bytes) -> List[tuple[int, str]]:
    """Return list of (page_number, page_text) for a PDF. Pages are 1-indexed."""
    pages: List[tuple[int, str]] = []
    reader = PdfReader(io.BytesIO(data))
    for idx, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append((idx, _clean_text(text)))
    return pages


def extract_text_docx(data: bytes) -> List[tuple[int, str]]:
    """DOCX has no real pages; we return ([1, full_text]) and rely on clause splitter."""
    from docx import Document  # imported lazily so app loads even if docx is broken

    doc = Document(io.BytesIO(data))
    parts: List[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    return [(1, _clean_text("\n".join(parts)))]


def extract_text_ocr(data: bytes) -> List[tuple[int, str]]:
    """OCR fallback for scanned PDFs. Best-effort; returns [] if OCR stack missing."""
    try:
        from pdf2image import convert_from_bytes
        import pytesseract
    except Exception:
        return []
    try:
        images = convert_from_bytes(data, dpi=200)
    except Exception:
        return []
    pages: List[tuple[int, str]] = []
    for idx, img in enumerate(images, start=1):
        try:
            text = pytesseract.image_to_string(img)
        except Exception:
            text = ""
        pages.append((idx, _clean_text(text)))
    return pages


# Heading patterns for clause splitting. Order matters - more specific first.
_HEADING_PATTERNS = [
    # "1.", "1)", "1.1", "1.1.1", "Section 1", "Article 1", "Clause 1"
    re.compile(r"^\s*(?:section|article|clause)\s+\d+[\.\:\)]?\s+", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*\d+(?:\.\d+){0,3}[\.\)]\s+\S", re.MULTILINE),
    re.compile(r"^\s*[A-Z]\.\s+\S", re.MULTILINE),  # A. B. C.
    re.compile(r"^\s*\([a-z]\)\s+\S", re.MULTILINE),  # (a) (b) (c)
]


def _split_into_clauses(text: str) -> List[str]:
    """Split a document into clause-sized chunks using headings, then paragraphs as fallback."""
    if not text.strip():
        return []

    indices: List[int] = [0]
    for pat in _HEADING_PATTERNS:
        for m in pat.finditer(text):
            indices.append(m.start())
    indices = sorted(set(indices))

    raw_chunks: List[str]
    if len(indices) >= 3:  # heading split looks reasonable
        indices.append(len(text))
        raw_chunks = [text[indices[i]:indices[i + 1]].strip() for i in range(len(indices) - 1)]
    else:
        raw_chunks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

    # Merge tiny fragments (< 25 chars) into the previous chunk
    merged: List[str] = []
    for ch in raw_chunks:
        if not ch:
            continue
        if merged and len(ch) < 25:
            merged[-1] = merged[-1] + " " + ch
        else:
            merged.append(ch)

    # Split overly long chunks (> 1800 chars) at sentence boundaries
    final: List[str] = []
    for ch in merged:
        if len(ch) <= 1800:
            final.append(ch)
            continue
        sentences = re.split(r"(?<=[\.\?\!])\s+(?=[A-Z])", ch)
        buf = ""
        for s in sentences:
            if len(buf) + len(s) + 1 > 1500 and buf:
                final.append(buf.strip())
                buf = s
            else:
                buf = (buf + " " + s) if buf else s
        if buf.strip():
            final.append(buf.strip())
    return final


def _heading_for(chunk: str) -> Optional[str]:
    first_line = chunk.split("\n", 1)[0].strip()
    if 0 < len(first_line) <= 120:
        return first_line
    return None


def parse_document(filename: str, data: bytes) -> tuple[str, List[Clause]]:
    """Top-level entry. Returns (full_text, clauses).

    Strategy:
      - .pdf : pypdf; if total chars < 200, fall back to OCR
      - .docx: python-docx
      - else : try PDF then DOCX
    """
    name = (filename or "").lower()
    pages: List[tuple[int, str]] = []

    if name.endswith(".pdf"):
        pages = extract_text_pdf(data)
        total_chars = sum(len(p) for _, p in pages)
        if total_chars < 200:
            ocr_pages = extract_text_ocr(data)
            if ocr_pages:
                pages = ocr_pages
    elif name.endswith(".docx"):
        pages = extract_text_docx(data)
    else:
        try:
            pages = extract_text_pdf(data)
        except Exception:
            pages = []
        if not pages or sum(len(p) for _, p in pages) < 50:
            try:
                pages = extract_text_docx(data)
            except Exception:
                pass

    if not pages:
        return "", []

    full_text = "\n\n".join(p for _, p in pages if p).strip()

    # Build (page_index_for_offset) map so we can attribute each clause to a page
    page_offsets: List[tuple[int, int]] = []  # (page_num, end_offset)
    cursor = 0
    pieces: List[str] = []
    for page_num, page_text in pages:
        if not page_text:
            continue
        if pieces:
            cursor += 2  # the "\n\n" join
        pieces.append(page_text)
        cursor += len(page_text)
        page_offsets.append((page_num, cursor))

    chunks = _split_into_clauses(full_text)
    clauses: List[Clause] = []
    search_from = 0
    for i, chunk in enumerate(chunks):
        offset = full_text.find(chunk, search_from)
        if offset == -1:
            offset = search_from
        end = offset + len(chunk)
        search_from = end
        page = next((pn for pn, eo in page_offsets if offset < eo), None)
        clauses.append(
            Clause(
                id=i + 1,
                text=chunk,
                page=page,
                heading=_heading_for(chunk),
                char_start=offset,
                char_end=end,
            )
        )
    return full_text, clauses

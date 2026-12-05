"""Modules 1-3: validate PDFs, extract text per page (with metadata) and split into chunks."""
from __future__ import annotations

import io
import os
import re
from dataclasses import dataclass, asdict

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "10"))
MAX_PAGES = 300
CHUNK_SIZE = 900       # brief suggests 700-1000 characters
CHUNK_OVERLAP = 120    # brief suggests 100-150 characters


class DocumentError(ValueError):
    """Unsupported, oversized, empty, encrypted or unreadable document."""


@dataclass
class Chunk:
    text: str
    source: str      # document name
    page: int        # 1-based page number
    chunk_id: int

    def to_dict(self) -> dict:
        return asdict(self)


def validate_pdf(filename: str, data: bytes) -> None:
    if not filename.lower().endswith(".pdf"):
        raise DocumentError(f"{filename}: only PDF files are supported.")
    if not data:
        raise DocumentError(f"{filename}: the file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise DocumentError(f"{filename}: larger than {MAX_UPLOAD_MB} MB.")
    if not data.lstrip()[:5] == b"%PDF-":
        raise DocumentError(f"{filename}: this does not look like a valid PDF.")


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=\w)", "", text)          # re-join words split by hyphen at line end
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_pdf(filename: str, data: bytes) -> list[dict]:
    """Return [{'text', 'source', 'page'}] for every non-empty page (empty pages are skipped)."""
    validate_pdf(filename, data)
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise DocumentError(f"{filename}: the PDF is password protected.")
        if len(reader.pages) > MAX_PAGES:
            raise DocumentError(f"{filename}: more than {MAX_PAGES} pages.")
        pages = []
        for i, page in enumerate(reader.pages, start=1):
            text = _clean(page.extract_text() or "")
            if text:                                # skip empty pages safely
                pages.append({"text": text, "source": filename, "page": i})
    except DocumentError:
        raise
    except Exception as exc:
        raise DocumentError(f"{filename}: could not read the PDF ({exc}).") from exc
    if not pages:
        raise DocumentError(f"{filename}: no text found. It may be a scanned PDF (OCR is not supported).")
    return pages


def split_pages(pages: list[dict], start_id: int = 0) -> list[Chunk]:
    """Split page text into overlapping chunks. Every chunk keeps its document and page."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks, cid = [], start_id
    for p in pages:
        for piece in splitter.split_text(p["text"]):
            chunks.append(Chunk(piece, p["source"], p["page"], cid))
            cid += 1
    return chunks


def load_and_chunk(files: list[tuple[str, bytes]]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for name, data in files:
        chunks += split_pages(load_pdf(name, data), start_id=len(chunks))
    return chunks

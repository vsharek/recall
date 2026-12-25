"""
pdf_service.py - check, save and read PDF files, then cut the text into chunks.

Why chunks? A PDF can be hundreds of pages. A small model can only read a few
pages at a time, so we cut the text into small pieces ("chunks") and later
give the model only the few pieces that match the question.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

import config


class PdfError(Exception):
    """A problem with an uploaded PDF, with a student-friendly message."""


@dataclass
class Chunk:
    text: str
    page: int  # page number as humans count it (starts at 1)
    index: int  # position of this chunk in the document


# ------------------------------------------------------------------ validate + save
def validate_pdf(filename: str, data: bytes) -> None:
    if not filename.lower().endswith(".pdf"):
        raise PdfError(f"'{filename}' is not a PDF. Please upload a .pdf file.")
    if not data:
        raise PdfError(f"'{filename}' is empty (0 bytes).")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > config.MAX_UPLOAD_MB:
        raise PdfError(
            f"'{filename}' is {size_mb:.1f} MB. The limit is {config.MAX_UPLOAD_MB} MB."
        )
    # Every real PDF starts with the bytes "%PDF" (sometimes after a little junk).
    if b"%PDF" not in data[:1024]:
        raise PdfError(f"'{filename}' does not look like a real PDF (it may be renamed or corrupted).")


def file_id(data: bytes) -> str:
    """A fingerprint of the file content. Same file = same id, even if renamed."""
    return hashlib.sha256(data).hexdigest()[:16]


def safe_name(filename: str) -> str:
    """Remove folders and odd characters so a filename can't escape data/uploads/."""
    name = Path(filename).name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip() or "document.pdf"
    return name[:120]


def save_upload(filename: str, data: bytes) -> Path:
    path = config.UPLOAD_DIR / f"{file_id(data)}_{safe_name(filename)}"
    path.write_bytes(data)
    return path


# ------------------------------------------------------------------ extract
def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for pages that contain text."""
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")  # many "protected" PDFs open with an empty password
            except Exception as exc:  # noqa: BLE001
                raise PdfError("This PDF is password-protected. Remove the password and upload again.") from exc
        pages = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:  # noqa: BLE001 - one bad page should not break the whole file
                text = ""
            text = clean_text(text)
            if text:
                pages.append((number, text))
    except PdfError:
        raise
    except (PdfReadError, ValueError, KeyError, OSError) as exc:
        raise PdfError(f"Could not read this PDF - it may be corrupted. ({exc})") from exc

    if not pages:
        raise PdfError(
            "No text found in this PDF. It is probably a scanned image. "
            "This lab does not include OCR, so please upload a text-based PDF."
        )
    return pages


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # join words broken by hyphen at line end
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ------------------------------------------------------------------ chunk
def chunk_pages(
    pages: list[tuple[int, str]],
    size: int | None = None,
    overlap: int | None = None,
) -> list[Chunk]:
    """
    Cut each page into chunks of about `size` characters.
    Neighbouring chunks share `overlap` characters so a sentence that is cut
    in half still appears whole in one of the chunks.
    Chunks never cross a page, so every chunk has an exact page number.
    """
    size = size or config.CHUNK_SIZE
    overlap = config.CHUNK_OVERLAP if overlap is None else overlap
    overlap = min(overlap, size // 2)

    chunks: list[Chunk] = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            end = min(start + size, len(text))
            if end < len(text):
                # Prefer to cut at a paragraph, sentence or word boundary.
                window = text[start:end]
                for sep in ("\n\n", ". ", "\n", " "):
                    cut = window.rfind(sep)
                    if cut > size * 0.5:
                        end = start + cut + len(sep)
                        break
            piece = text[start:end].strip()
            if len(piece) > 20:  # skip tiny fragments like lone page numbers
                chunks.append(Chunk(text=piece, page=page_no, index=len(chunks)))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks

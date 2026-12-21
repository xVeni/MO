"""Document loading, text extraction (PDF/TXT/Markdown), cleaning and normalization."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class DocumentPage:
    """Single page or logical section extracted from a document."""

    text: str
    source: str
    file_path: str
    file_type: str
    page: int
    metadata: dict = field(default_factory=dict)


def clean_text(text: str) -> str:
    """Normalize whitespace, line breaks, hyphenation and control characters."""
    if not text:
        return ""
    # Replace non-breaking spaces and zero-width characters
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    # Normalize CRLF / CR
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove hyphenated line breaks inside Cyrillic/Latin words
    text = re.sub(r"([А-Яа-яЁёA-Za-z])-\n([А-Яа-яЁёA-Za-z])", r"\1\2", text)
    # Collapse excessive spaces/tabs on a single line
    text = re.sub(r"[ \t]+", " ", text)
    # Collapse 3+ newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Strip trailing spaces per line
    lines = [line.strip() for line in text.split("\n")]
    text = "\n".join(lines).strip()
    return text


def load_pdf(file_path: Path) -> List[DocumentPage]:
    """Extract text page-by-page from a PDF using PyMuPDF (fitz)."""
    import fitz  # PyMuPDF

    pages: List[DocumentPage] = []
    with fitz.open(str(file_path)) as doc:
        total_pages = len(doc)
        for idx, page in enumerate(doc, start=1):
            raw_text = page.get_text("text")
            cleaned = clean_text(raw_text)
            if not cleaned:
                continue
            pages.append(
                DocumentPage(
                    text=cleaned,
                    source=file_path.name,
                    file_path=str(file_path.resolve()),
                    file_type="pdf",
                    page=idx,
                    metadata={"total_pages": total_pages},
                )
            )
    logger.info("Loaded PDF '%s': %d non-empty pages", file_path.name, len(pages))
    return pages


def load_text_file(file_path: Path, file_type: str) -> List[DocumentPage]:
    """Load TXT or Markdown file, splitting optional explicit page markers."""
    encodings = ("utf-8", "utf-8-sig", "cp1251")
    raw_text: Optional[str] = None
    last_err: Optional[Exception] = None
    for enc in encodings:
        try:
            raw_text = file_path.read_text(encoding=enc)
            break
        except UnicodeDecodeError as exc:
            last_err = exc
    if raw_text is None:
        raise RuntimeError(f"Could not decode {file_path}: {last_err}")

    # Split on explicit form-feed or markdown page marker if present
    raw_pages = re.split(r"\f|<!--\s*page\s*break\s*-->", raw_text, flags=re.IGNORECASE)
    pages: List[DocumentPage] = []
    for idx, part in enumerate(raw_pages, start=1):
        cleaned = clean_text(part)
        if not cleaned:
            continue
        pages.append(
            DocumentPage(
                text=cleaned,
                source=file_path.name,
                file_path=str(file_path.resolve()),
                file_type=file_type,
                page=idx,
                metadata={"total_pages": len(raw_pages)},
            )
        )
    logger.info("Loaded %s '%s': %d pages/sections", file_type.upper(), file_path.name, len(pages))
    return pages


def load_document(file_path: str | Path) -> List[DocumentPage]:
    """Load a single supported document (PDF, TXT, MD)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix == ".txt":
        return load_text_file(path, "txt")
    if suffix in (".md", ".markdown"):
        return load_text_file(path, "markdown")
    raise ValueError(f"Unsupported file format: {suffix} ({path.name})")


def load_directory(directory: str | Path, extensions: Optional[Iterable[str]] = None) -> List[DocumentPage]:
    """Recursively load all supported documents from a directory."""
    root = Path(directory)
    if not root.exists():
        raise FileNotFoundError(f"Directory not found: {root}")
    allowed = set(e.lower() for e in (extensions or (".pdf", ".txt", ".md", ".markdown")))
    files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed)
    all_pages: List[DocumentPage] = []
    for fpath in files:
        try:
            all_pages.extend(load_document(fpath))
        except Exception as exc:
            logger.exception("Failed to load document '%s': %s", fpath, exc)
    logger.info("Loaded %d total pages from %d files in '%s'", len(all_pages), len(files), root)
    return all_pages

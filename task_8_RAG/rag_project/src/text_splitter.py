"""Text chunking with configurable chunk size, overlap, and metadata preservation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Sequence

from .document_loader import DocumentPage

logger = logging.getLogger(__name__)


@dataclass
class TextChunk:
    """Single chunk indexed for retrieval."""

    chunk_id: str
    text: str
    source: str
    file_path: str
    file_type: str
    page: int
    chunk_index: int
    char_start: int
    char_end: int
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "source": self.source,
            "file_path": self.file_path,
            "file_type": self.file_type,
            "page": self.page,
            "chunk_index": self.chunk_index,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TextChunk":
        return cls(**data)


def _find_boundary(text: str, start: int, end: int, min_end: int) -> int:
    """Prefer breaking at paragraph, sentence, or whitespace boundary."""
    window = text[min_end:end]
    for sep in ("\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " "):
        pos = window.rfind(sep)
        if pos != -1:
            return min_end + pos + len(sep)
    return end


def split_page(
    doc_page: DocumentPage,
    chunk_size: int = 600,
    chunk_overlap: int = 120,
    min_chunk_length: int = 60,
) -> List[TextChunk]:
    """Split a single DocumentPage into overlapping TextChunk objects."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    text = doc_page.text.strip()
    if not text:
        return []

    chunks: List[TextChunk] = []
    n = len(text)
    start = 0
    idx = 0
    safe_source = re.sub(r"[^A-Za-z0-9А-Яа-яЁё._-]+", "_", doc_page.source)

    while start < n:
        raw_end = min(start + chunk_size, n)
        if raw_end < n:
            min_end = start + int(chunk_size * 0.6)
            end = _find_boundary(text, start, raw_end, min_end)
        else:
            end = n

        piece = text[start:end].strip()
        if len(piece) >= min_chunk_length or (idx == 0 and piece):
            chunk_id = f"{safe_source}__p{doc_page.page}__c{idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    text=piece,
                    source=doc_page.source,
                    file_path=doc_page.file_path,
                    file_type=doc_page.file_type,
                    page=doc_page.page,
                    chunk_index=idx,
                    char_start=start,
                    char_end=end,
                    metadata=dict(doc_page.metadata),
                )
            )
            idx += 1

        if end >= n:
            break
        next_start = max(start + 1, end - chunk_overlap)
        # Snap overlap start forward to a clean word start if possible
        space_pos = text.find(" ", next_start, min(end, next_start + 40))
        if space_pos != -1 and next_start > start + 1:
            next_start = space_pos + 1
        start = next_start

    return chunks


def split_documents(
    pages: Sequence[DocumentPage],
    chunk_size: int = 600,
    chunk_overlap: int = 120,
    min_chunk_length: int = 60,
) -> List[TextChunk]:
    """Split a list of DocumentPage objects into chunks."""
    all_chunks: List[TextChunk] = []
    for page in pages:
        all_chunks.extend(
            split_page(
                page,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                min_chunk_length=min_chunk_length,
            )
        )
    logger.info(
        "Split %d pages into %d chunks (size=%d, overlap=%d)",
        len(pages),
        len(all_chunks),
        chunk_size,
        chunk_overlap,
    )
    return all_chunks

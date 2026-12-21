"""Automated tests for core RAG functionality: loading, splitting, indexing, retrieval, citations."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.document_loader import load_directory
from src.pipeline import RAGPipeline
from src.text_splitter import split_documents


@pytest.fixture(scope="module")
def pipeline() -> RAGPipeline:
    pipe = RAGPipeline(config_path="config.yaml", project_root=PROJECT_ROOT)
    pipe.build_index(force_rebuild=False)
    return pipe


def test_document_loading_supports_pdf_txt_md() -> None:
    pages = load_directory(PROJECT_ROOT / "data" / "raw")
    types = {p.file_type for p in pages}
    assert "markdown" in types
    assert "txt" in types
    assert "pdf" in types
    summary_pages = [p for p in pages if p.source == "course_summary_logic.pdf"]
    assert len(summary_pages) == 3
    assert {p.page for p in summary_pages} == {1, 2, 3}


def test_chunk_splitting_metadata() -> None:
    pages = load_directory(PROJECT_ROOT / "data" / "raw")
    chunks = split_documents(pages, chunk_size=600, chunk_overlap=120, min_chunk_length=60)
    assert len(chunks) > len(pages)
    assert all(c.source and c.page >= 1 and c.text for c in chunks)


def test_known_question_returns_cited_answer(pipeline: RAGPipeline) -> None:
    resp = pipeline.answer("Что представляет собой семантика Крипке для модальной логики?", method="hybrid", top_k=5)
    assert not resp.abstained
    assert resp.answer != "Не знаю"
    assert len(resp.sources) > 0
    assert "02_nonclassical_logics.md" in resp.answer or any(s["source"] == "02_nonclassical_logics.md" for s in resp.sources)


def test_pdf_question_returns_page_number(pipeline: RAGPipeline) -> None:
    resp = pipeline.answer("Какой является задача SAT согласно теореме Кука Левина 1971?", method="hybrid", top_k=5)
    assert any(s["source"] == "course_summary_logic.pdf" and s["page"] == 1 for s in resp.sources)

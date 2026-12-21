"""Unit tests for the multi-level HallucinationGuard."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.hallucination_guard import HallucinationGuard
from src.retrieval import RetrievedItem
from src.text_splitter import TextChunk


def _make_item(text: str, dense_score: float, source: str = "doc.md", page: int = 1) -> RetrievedItem:
    chunk = TextChunk(
        chunk_id="c1",
        text=text,
        source=source,
        file_path=source,
        file_type="markdown",
        page=page,
        chunk_index=0,
        char_start=0,
        char_end=len(text),
    )
    return RetrievedItem(chunk=chunk, score=dense_score, dense_score=dense_score, method="dense", rank=1)


def test_low_cosine_similarity_rejected() -> None:
    guard = HallucinationGuard(similarity_threshold=0.50)
    items = [_make_item("Дескрипционная логика является основой онтологий OWL 2.", dense_score=0.25)]
    dec = guard.check_retrieval("Какая температура на Марсе зимой?", items)
    assert not dec.should_answer
    assert not dec.checks["level1_cosine_top1"]


def test_ungrounded_answer_rejected_at_level4() -> None:
    guard = HallucinationGuard(similarity_threshold=0.40, min_answer_grounding=0.35)
    items = [_make_item("Онтология в информатике определяется как явная формальная спецификация концептуализации.", dense_score=0.72)]
    pre = guard.check_retrieval("Что такое онтология в информатике?", items)
    assert pre.should_answer
    fabricated = "Юрий Гагарин полетел в космос 12 апреля 1961 года на корабле Восток-1 с Байконура."
    fin = guard.verify_answer(fabricated, items, pre)
    assert not fin.should_answer
    assert not fin.checks["level4_answer_grounding"]

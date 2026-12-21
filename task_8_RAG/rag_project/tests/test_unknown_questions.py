"""Automated tests ensuring out-of-KB questions trigger strict 'Не знаю' abstention."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import RAGPipeline


@pytest.fixture(scope="module")
def pipeline() -> RAGPipeline:
    pipe = RAGPipeline(config_path="config.yaml", project_root=PROJECT_ROOT)
    pipe.build_index(force_rebuild=False)
    return pipe


def test_unknown_questions_abstain(pipeline: RAGPipeline) -> None:
    with (PROJECT_ROOT / "data" / "processed" / "test_questions.json").open("r", encoding="utf-8") as f:
        unknown = [q for q in json.load(f) if not q["is_answerable"]]
    assert len(unknown) >= 3
    for q in unknown:
        resp = pipeline.answer(q["question"], method="hybrid", top_k=5)
        assert resp.abstained is True, f"Should abstain on unknown question: {q['question']} (sim={resp.guard.top_similarity})"
        assert resp.answer == "Не знаю"

"""Lightweight lexical-semantic reranker (no extra large neural model required)."""

from __future__ import annotations

from typing import List, Sequence

from .retrieval import RetrievedItem, tokenize_ru


class LightweightReranker:
    """Re-ranks candidate chunks using dense similarity + exact/stem lexical overlap.

    Designed for RTX 4060 8 GB so no second large embedding or cross-encoder model
    needs to be loaded into VRAM.
    """

    def __init__(self, dense_weight: float = 0.72, overlap_weight: float = 0.28) -> None:
        self.dense_weight = float(dense_weight)
        self.overlap_weight = float(overlap_weight)

    def rerank(self, query: str, items: Sequence[RetrievedItem], top_k: int = 5) -> List[RetrievedItem]:
        if not items:
            return []
        q_tokens = set(tokenize_ru(query))
        rescored: List[RetrievedItem] = []

        max_dense = max((it.dense_score for it in items), default=1.0) or 1.0
        for it in items:
            c_tokens = set(tokenize_ru(it.chunk.text))
            overlap = (len(q_tokens & c_tokens) / len(q_tokens)) if q_tokens else 0.0
            norm_dense = max(0.0, it.dense_score) / max_dense if max_dense > 0 else 0.0
            combined = self.dense_weight * norm_dense + self.overlap_weight * overlap
            rescored.append(
                RetrievedItem(
                    chunk=it.chunk,
                    score=float(combined),
                    dense_score=it.dense_score,
                    bm25_score=it.bm25_score,
                    method=f"{it.method}+rerank",
                    metadata={**it.metadata, "lexical_overlap": round(overlap, 4)},
                )
            )
        rescored.sort(key=lambda x: x.score, reverse=True)
        out = rescored[:top_k]
        for rank, item in enumerate(out, start=1):
            item.rank = rank
        return out

"""Retrieval engines: Dense (FAISS + Kasya-embed-150M), BM25, and Hybrid Search (RRF / linear)."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi

from .embeddings import KasyaEmbedder
from .text_splitter import TextChunk
from .vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

# Compact Russian + English stopword set for BM25 and lexical overlap checks
RUSSIAN_STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще", "нет",
    "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли", "если",
    "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь", "опять",
    "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей", "может", "они",
    "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем", "была",
    "сам", "чтоб", "без", "будто", "чего", "раз", "тоже", "себе", "под", "будет",
    "ж", "тогда", "кто", "этот", "того", "потому", "этого", "какой", "совсем",
    "этом", "это", "эти", "этих", "эта", "при", "между", "более", "таких",
    "является", "являются", "также", "какие", "такой", "такая", "такие",
    "the", "a", "an", "of", "in", "to", "for", "and", "or", "is", "are", "be",
}


def tokenize_ru(text: str, remove_stopwords: bool = True) -> List[str]:
    """Tokenize Russian/English text with lightweight suffix normalization for BM25."""
    tokens = re.findall(r"[а-яёa-z0-9]+", text.lower())
    out: List[str] = []
    for tok in tokens:
        if len(tok) <= 1:
            continue
        if remove_stopwords and tok in RUSSIAN_STOPWORDS:
            continue
        # Lightweight Russian stem-like prefix truncation for very long inflected words
        # (kept conservative so short technical terms like 'OWL', 'RDF', 'RAG' stay intact)
        if len(tok) >= 6 and re.match(r"^[а-яё]+$", tok):
            tok = tok[: min(len(tok), max(5, len(tok) - 2))]
        out.append(tok)
    return out


@dataclass
class RetrievedItem:
    """Single retrieved chunk with detailed scoring breakdown."""

    chunk: TextChunk
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0
    method: str = "dense"
    rank: int = 0
    metadata: dict = field(default_factory=dict)


class BM25Retriever:
    """Lexical BM25 retriever over indexed TextChunk objects."""

    def __init__(self, chunks: Sequence[TextChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokenized_corpus = [tokenize_ru(c.text) for c in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus, k1=k1, b=b) if self.tokenized_corpus else None

    def search(self, query: str, top_k: int = 5) -> List[RetrievedItem]:
        if not self.bm25 or not self.chunks:
            return []
        q_tokens = tokenize_ru(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][: min(top_k, len(self.chunks))]
        items: List[RetrievedItem] = []
        for rank, idx in enumerate(top_indices, start=1):
            sc = float(scores[idx])
            items.append(
                RetrievedItem(
                    chunk=self.chunks[int(idx)],
                    score=sc,
                    bm25_score=sc,
                    method="bm25",
                    rank=rank,
                )
            )
        return items


class DenseRetriever:
    """Dense vector retriever backed by FAISS and Kasya-embed-150M."""

    def __init__(self, vector_store: FAISSVectorStore, embedder: KasyaEmbedder) -> None:
        self.vector_store = vector_store
        self.embedder = embedder

    def search(self, query: str, top_k: int = 5) -> List[RetrievedItem]:
        q_vec = self.embedder.encode_query(query, normalize=self.vector_store.normalized)
        raw = self.vector_store.search(q_vec, top_k=top_k)
        return [
            RetrievedItem(
                chunk=chunk,
                score=float(score),
                dense_score=float(score),
                method="dense",
                rank=rank,
            )
            for rank, (chunk, score) in enumerate(raw, start=1)
        ]


class HybridRetriever:
    """Combines Dense Retrieval and BM25 using Reciprocal Rank Fusion (RRF) or linear blending."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        strategy: str = "rrf",
        alpha: float = 0.65,
        rrf_k: int = 60,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.strategy = strategy.lower()
        self.alpha = float(alpha)
        self.rrf_k = int(rrf_k)

    def search(self, query: str, top_k: int = 5, candidate_pool: int = 20) -> List[RetrievedItem]:
        pool = max(top_k, candidate_pool)
        dense_items = self.dense_retriever.search(query, top_k=pool)
        bm25_items = self.bm25_retriever.search(query, top_k=pool)

        by_id: Dict[str, TextChunk] = {}
        dense_scores: Dict[str, float] = {}
        bm25_scores: Dict[str, float] = {}
        dense_ranks: Dict[str, int] = {}
        bm25_ranks: Dict[str, int] = {}

        for item in dense_items:
            cid = item.chunk.chunk_id
            by_id[cid] = item.chunk
            dense_scores[cid] = item.dense_score
            dense_ranks[cid] = item.rank

        for item in bm25_items:
            cid = item.chunk.chunk_id
            by_id[cid] = item.chunk
            bm25_scores[cid] = item.bm25_score
            bm25_ranks[cid] = item.rank

        if not by_id:
            return []

        fused: List[RetrievedItem] = []
        if self.strategy == "linear":
            d_vals = list(dense_scores.values())
            b_vals = list(bm25_scores.values())
            d_min, d_max = (min(d_vals), max(d_vals)) if d_vals else (0.0, 1.0)
            b_min, b_max = (min(b_vals), max(b_vals)) if b_vals else (0.0, 1.0)

            for cid, chunk in by_id.items():
                d_raw = dense_scores.get(cid, 0.0)
                b_raw = bm25_scores.get(cid, 0.0)
                d_norm = (d_raw - d_min) / (d_max - d_min) if d_max > d_min else 0.0
                b_norm = (b_raw - b_min) / (b_max - b_min) if b_max > b_min else 0.0
                score = self.alpha * d_norm + (1.0 - self.alpha) * b_norm
                fused.append(
                    RetrievedItem(
                        chunk=chunk,
                        score=float(score),
                        dense_score=float(d_raw),
                        bm25_score=float(b_raw),
                        method="hybrid_linear",
                    )
                )
        else:
            # Reciprocal Rank Fusion (RRF)
            for cid, chunk in by_id.items():
                r_score = 0.0
                if cid in dense_ranks:
                    r_score += 1.0 / (self.rrf_k + dense_ranks[cid])
                if cid in bm25_ranks:
                    r_score += 1.0 / (self.rrf_k + bm25_ranks[cid])
                fused.append(
                    RetrievedItem(
                        chunk=chunk,
                        score=float(r_score),
                        dense_score=float(dense_scores.get(cid, 0.0)),
                        bm25_score=float(bm25_scores.get(cid, 0.0)),
                        method="hybrid_rrf",
                    )
                )

        fused.sort(key=lambda x: x.score, reverse=True)
        out = fused[:top_k]
        for rank, item in enumerate(out, start=1):
            item.rank = rank
        return out


def timed_search(retriever, query: str, top_k: int = 5) -> Tuple[List[RetrievedItem], float]:
    """Run retrieval and measure latency in milliseconds."""
    t0 = time.perf_counter()
    results = retriever.search(query, top_k=top_k)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return results, elapsed_ms

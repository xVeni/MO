"""FAISS vector store with persistent save/load and chunk metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from .text_splitter import TextChunk

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    """FAISS index wrapper supporting inner-product (cosine on L2-normalized) and L2 search."""

    def __init__(self, dim: int, metric: str = "ip", normalized: bool = True) -> None:
        self.dim = int(dim)
        self.metric = metric.lower()
        self.normalized = normalized
        if self.metric == "ip":
            self.index = faiss.IndexFlatIP(self.dim)
        elif self.metric == "l2":
            self.index = faiss.IndexFlatL2(self.dim)
        else:
            raise ValueError(f"Unsupported FAISS metric: {metric}")
        self.chunks: List[TextChunk] = []
        self.manifest: Dict = {}

    def add(self, embeddings: np.ndarray, chunks: Sequence[TextChunk]) -> None:
        if len(embeddings) != len(chunks):
            raise ValueError("Number of embeddings must match number of chunks")
        vecs = np.asarray(embeddings, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings shape (N, {self.dim}), got {vecs.shape}")
        if not np.isfinite(vecs).all():
            raise ValueError("Embeddings contain NaN or Inf values")
        self.index.add(vecs)
        self.chunks.extend(chunks)
        logger.info("Added %d vectors to FAISS index (total=%d)", len(chunks), self.index.ntotal)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> List[Tuple[TextChunk, float]]:
        if self.index.ntotal == 0:
            return []
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        k = min(top_k, self.index.ntotal)
        scores, indices = self.index.search(q, k)
        results: List[Tuple[TextChunk, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            if self.metric == "l2":
                # Convert L2 distance to bounded similarity for downstream guards
                sim_score = float(1.0 / (1.0 + score))
            else:
                sim_score = float(score)
            results.append((self.chunks[idx], sim_score))
        return results

    def save(self, directory: str | Path, manifest: Optional[dict] = None) -> Dict[str, int]:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        index_path = out_dir / "faiss.index"
        chunks_path = out_dir / "chunks.json"
        meta_path = out_dir / "manifest.json"

        # Use serialize_index + Python binary I/O to support Unicode/Cyrillic paths on Windows
        serialized = faiss.serialize_index(self.index)
        index_path.write_bytes(serialized.tobytes())
        with chunks_path.open("w", encoding="utf-8") as f:
            json.dump([c.to_dict() for c in self.chunks], f, ensure_ascii=False, indent=2)

        saved_meta = {
            "dim": self.dim,
            "metric": self.metric,
            "normalized": self.normalized,
            "num_vectors": int(self.index.ntotal),
            "num_chunks": len(self.chunks),
        }
        if manifest:
            saved_meta.update(manifest)
        self.manifest = saved_meta
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(saved_meta, f, ensure_ascii=False, indent=2)

        sizes = {
            "index_bytes": index_path.stat().st_size,
            "chunks_bytes": chunks_path.stat().st_size,
            "total_bytes": index_path.stat().st_size + chunks_path.stat().st_size + meta_path.stat().st_size,
        }
        logger.info("Saved FAISS index to '%s' (%.2f KB total)", out_dir, sizes["total_bytes"] / 1024.0)
        return sizes

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSVectorStore":
        in_dir = Path(directory)
        index_path = in_dir / "faiss.index"
        chunks_path = in_dir / "chunks.json"
        meta_path = in_dir / "manifest.json"
        if not (index_path.exists() and chunks_path.exists() and meta_path.exists()):
            raise FileNotFoundError(f"Incomplete FAISS index directory: {in_dir}")

        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        store = cls(dim=meta["dim"], metric=meta.get("metric", "ip"), normalized=meta.get("normalized", True))
        raw_bytes = np.frombuffer(index_path.read_bytes(), dtype=np.uint8)
        store.index = faiss.deserialize_index(raw_bytes)
        with chunks_path.open("r", encoding="utf-8") as f:
            store.chunks = [TextChunk.from_dict(item) for item in json.load(f)]
        store.manifest = meta
        logger.info("Loaded FAISS index from '%s' (%d vectors)", in_dir, store.index.ntotal)
        return store

    @staticmethod
    def exists(directory: str | Path) -> bool:
        d = Path(directory)
        return (d / "faiss.index").exists() and (d / "chunks.json").exists() and (d / "manifest.json").exists()

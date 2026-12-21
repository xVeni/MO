"""End-to-end RAG pipeline tying together loading, splitting, embedding, FAISS, BM25, Hybrid Search, guard, and generation."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import yaml

from .document_loader import load_directory
from .embeddings import KasyaEmbedder
from .generation import AnswerGenerator
from .hallucination_guard import GuardDecision, HallucinationGuard
from .reranking import LightweightReranker
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, RetrievedItem
from .text_splitter import split_documents
from .vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)


def load_config(config_path: str | Path = "config.yaml") -> Dict:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


@dataclass
class RAGResponse:
    """Structured answer returned by the RAG system."""

    query: str
    answer: str
    abstained: bool
    sources: List[Dict]
    guard: GuardDecision
    retrieval_method: str
    latency_ms: float
    retrieved_items: List[RetrievedItem] = field(default_factory=list)


class RAGPipeline:
    """Complete Russian RAG system powered by Quakeer444/Kasya-embed-150M."""

    def __init__(self, config_path: str | Path = "config.yaml", project_root: str | Path = ".") -> None:
        self.root = Path(project_root).resolve()
        self.config = load_config(self.root / config_path if not Path(config_path).is_absolute() else config_path)

        emb_cfg = self.config["embedding"]
        self.embedder = KasyaEmbedder(
            repo_id=emb_cfg["repo_id"],
            local_dir=self.root / emb_cfg["local_dir"],
            device=emb_cfg.get("device", "auto"),
            dtype=emb_cfg.get("dtype", "fp16"),
            batch_size=emb_cfg.get("batch_size", 16),
            max_seq_length=emb_cfg.get("max_seq_length", 2048),
            normalize_embeddings=emb_cfg.get("normalize_embeddings", True),
            query_prompt=emb_cfg.get("query_prompt", ""),
            document_prompt=emb_cfg.get("document_prompt", ""),
        )

        g_cfg = self.config["hallucination_guard"]
        self.guard = HallucinationGuard(
            similarity_threshold=g_cfg.get("similarity_threshold", 0.45),
            min_mean_top_similarity=g_cfg.get("min_mean_top_similarity", 0.32),
            min_context_chars=g_cfg.get("min_context_chars", 80),
            min_lexical_overlap=g_cfg.get("min_lexical_overlap", 0.12),
            min_answer_grounding=g_cfg.get("min_answer_grounding", 0.20),
            abstention_text=g_cfg.get("abstention_text", "Не знаю"),
        )

        gen_cfg = self.config["generation"]
        self.generator = AnswerGenerator(
            backend=gen_cfg.get("backend", "extractive"),
            model_id=gen_cfg.get("model_id", "Qwen/Qwen2.5-1.5B-Instruct"),
            gguf_path=str(self.root / gen_cfg["gguf_path"]) if gen_cfg.get("gguf_path") else None,
            load_in_4bit=gen_cfg.get("load_in_4bit", True),
            max_new_tokens=gen_cfg.get("max_new_tokens", 320),
            temperature=gen_cfg.get("temperature", 0.0),
            system_prompt=gen_cfg.get("system_prompt", ""),
            abstention_text=g_cfg.get("abstention_text", "Не знаю"),
        )

        self.vector_store: Optional[FAISSVectorStore] = None
        self.dense_retriever: Optional[DenseRetriever] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid_retriever: Optional[HybridRetriever] = None
        self.reranker = LightweightReranker()

        self.index_dir = self.root / self.config["paths"]["indexes_dir"] / "default_faiss"

    def build_index(
        self,
        raw_dir: Optional[str | Path] = None,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        save: bool = True,
        force_rebuild: bool = False,
    ) -> Dict:
        """Build or load cached FAISS + BM25 index."""
        if not force_rebuild and FAISSVectorStore.exists(self.index_dir):
            logger.info("Loading existing persisted index from '%s'.", self.index_dir)
            self.vector_store = FAISSVectorStore.load(self.index_dir)
            self._init_retrievers()
            return {"status": "loaded_from_disk", "manifest": self.vector_store.manifest}

        src_dir = Path(raw_dir) if raw_dir else self.root / self.config["paths"]["raw_data_dir"]
        c_cfg = self.config["chunking"]
        cs = int(chunk_size or c_cfg["chunk_size"])
        co = int(chunk_overlap if chunk_overlap is not None else c_cfg["chunk_overlap"])
        min_len = int(c_cfg.get("min_chunk_length", 60))

        t0 = time.perf_counter()
        pages = load_directory(src_dir)
        chunks = split_documents(pages, chunk_size=cs, chunk_overlap=co, min_chunk_length=min_len)
        embeddings = self.embedder.encode_documents([c.text for c in chunks])
        embed_time_s = round(time.perf_counter() - t0, 3)

        self.vector_store = FAISSVectorStore(
            dim=self.embedder.embedding_dim,
            metric="ip",
            normalized=self.embedder.normalize_embeddings,
        )
        self.vector_store.add(embeddings, chunks)
        sizes = {}
        if save:
            sizes = self.vector_store.save(
                self.index_dir,
                manifest={
                    "repo_id": self.embedder.repo_id,
                    "chunk_size": cs,
                    "chunk_overlap": co,
                    "num_pages": len(pages),
                    "embed_time_s": embed_time_s,
                    "device": self.embedder.device,
                    "dtype": self.embedder.active_dtype,
                },
            )
        self._init_retrievers()
        return {
            "status": "built",
            "num_pages": len(pages),
            "num_chunks": len(chunks),
            "embed_time_s": embed_time_s,
            "index_sizes": sizes,
        }

    def _init_retrievers(self) -> None:
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized")
        r_cfg = self.config["retrieval"]
        self.dense_retriever = DenseRetriever(self.vector_store, self.embedder)
        self.bm25_retriever = BM25Retriever(
            self.vector_store.chunks,
            k1=r_cfg.get("bm25_k1", 1.5),
            b=r_cfg.get("bm25_b", 0.75),
        )
        self.hybrid_retriever = HybridRetriever(
            self.dense_retriever,
            self.bm25_retriever,
            strategy=r_cfg.get("hybrid_strategy", "rrf"),
            alpha=r_cfg.get("hybrid_alpha", 0.65),
            rrf_k=r_cfg.get("rrf_k", 60),
        )

    def retrieve(self, query: str, method: str = "hybrid", top_k: Optional[int] = None) -> List[RetrievedItem]:
        if self.dense_retriever is None or self.bm25_retriever is None or self.hybrid_retriever is None:
            self.build_index(force_rebuild=False)
        r_cfg = self.config["retrieval"]
        k = int(top_k or r_cfg.get("top_k", 5))
        m = method.lower()
        if m == "dense":
            items = self.dense_retriever.search(query, top_k=k)
        elif m == "bm25":
            items = self.bm25_retriever.search(query, top_k=k)
        else:
            items = self.hybrid_retriever.search(query, top_k=max(k, 10))
            if r_cfg.get("use_reranking", True):
                items = self.reranker.rerank(query, items, top_k=k)
            else:
                items = items[:k]
        return items

    def answer(self, query: str, method: str = "hybrid", top_k: Optional[int] = None) -> RAGResponse:
        t0 = time.perf_counter()
        items = self.retrieve(query, method=method, top_k=top_k)
        pre_guard = self.guard.check_retrieval(query, items)

        if not pre_guard.should_answer:
            final_guard = self.guard.verify_answer("", items, pre_guard)
            answer_text = self.guard.abstention_text
            abstained = True
        else:
            raw_answer = self.generator.generate(query, items)
            final_guard = self.guard.verify_answer(raw_answer, items, pre_guard)
            if not final_guard.should_answer:
                answer_text = self.guard.abstention_text
                abstained = True
            else:
                answer_text = raw_answer
                abstained = False

        sources = [
            {
                "rank": it.rank,
                "source": it.chunk.source,
                "page": it.chunk.page,
                "chunk_id": it.chunk.chunk_id,
                "dense_score": round(it.dense_score, 4),
                "bm25_score": round(it.bm25_score, 4),
                "score": round(it.score, 4),
                "snippet": it.chunk.text[:260] + ("..." if len(it.chunk.text) > 260 else ""),
            }
            for it in items
        ]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RAGResponse(
            query=query,
            answer=answer_text,
            abstained=abstained,
            sources=sources,
            guard=final_guard,
            retrieval_method=method,
            latency_ms=latency_ms,
            retrieved_items=items,
        )

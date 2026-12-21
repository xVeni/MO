"""Experiment 2: Compare Dense Retrieval (Kasya-embed-150M), BM25, and Hybrid Search (RRF / Linear)."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import aggregate_retrieval_metrics, is_chunk_relevant
from src.pipeline import RAGPipeline
from src.retrieval import HybridRetriever, timed_search

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def eval_retriever(name: str, retriever, questions: list, top_k: int = 5) -> dict:
    per_q_rel = []
    per_q_total = []
    latencies = []
    for q in questions:
        items, lat_ms = timed_search(retriever, q["question"], top_k=top_k)
        latencies.append(lat_ms)
        rels = [
            1 if is_chunk_relevant(it.chunk.source, it.chunk.text, q["expected_sources"], q["expected_keywords"]) else 0
            for it in items
        ]
        # Count total relevant chunks across whole corpus (estimated conservatively as at least 1)
        if hasattr(retriever, "chunks"):
            all_chunks = retriever.chunks
        elif hasattr(retriever, "dense_retriever"):
            all_chunks = retriever.dense_retriever.vector_store.chunks
        else:
            all_chunks = retriever.vector_store.chunks
        total_rel = sum(
            1 for c in all_chunks if is_chunk_relevant(c.source, c.text, q["expected_sources"], q["expected_keywords"])
        )
        per_q_rel.append(rels)
        per_q_total.append(max(1, total_rel))

    metrics = aggregate_retrieval_metrics(per_q_rel, per_q_total, ks=(1, 3, 5))
    metrics["method"] = name
    metrics["avg_latency_ms"] = round(sum(latencies) / len(latencies), 2)
    metrics["median_latency_ms"] = round(sorted(latencies)[len(latencies) // 2], 2)
    metrics["num_queries"] = len(questions)
    return metrics


def main() -> None:
    results_dir = PROJECT_ROOT / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    pipe = RAGPipeline(config_path="config.yaml", project_root=PROJECT_ROOT)
    build_info = pipe.build_index(force_rebuild=True)

    test_path = PROJECT_ROOT / "data" / "processed" / "test_questions.json"
    with test_path.open("r", encoding="utf-8") as f:
        all_q = json.load(f)
    answerable = [q for q in all_q if q["is_answerable"]]

    # Measure index sizes on disk
    idx_dir = pipe.index_dir
    faiss_size_kb = round((idx_dir / "faiss.index").stat().st_size / 1024.0, 2) if (idx_dir / "faiss.index").exists() else 0.0
    chunks_size_kb = round((idx_dir / "chunks.json").stat().st_size / 1024.0, 2) if (idx_dir / "chunks.json").exists() else 0.0

    # Compare 4 configurations on identical KB and queries
    hybrid_rrf = HybridRetriever(pipe.dense_retriever, pipe.bm25_retriever, strategy="rrf", rrf_k=60)
    hybrid_lin = HybridRetriever(pipe.dense_retriever, pipe.bm25_retriever, strategy="linear", alpha=0.65)
    hybrid_lin_50 = HybridRetriever(pipe.dense_retriever, pipe.bm25_retriever, strategy="linear", alpha=0.50)

    # Warm-up dense encoder once
    _ = pipe.dense_retriever.search(answerable[0]["question"], top_k=5)

    results = [
        eval_retriever("Dense (Kasya-embed-150M)", pipe.dense_retriever, answerable, top_k=5),
        eval_retriever("BM25 (Okapi)", pipe.bm25_retriever, answerable, top_k=5),
        eval_retriever("Hybrid (RRF, k=60)", hybrid_rrf, answerable, top_k=5),
        eval_retriever("Hybrid (Linear, α=0.65)", hybrid_lin, answerable, top_k=5),
        eval_retriever("Hybrid (Linear, α=0.50)", hybrid_lin_50, answerable, top_k=5),
    ]

    # Normalization ablation (normalized IP vs unnormalized L2 on dense)
    from src.vector_store import FAISSVectorStore
    from src.retrieval import DenseRetriever

    unnorm_embs = pipe.embedder.encode_documents([c.text for c in pipe.vector_store.chunks], normalize=False)
    l2_store = FAISSVectorStore(dim=pipe.embedder.embedding_dim, metric="l2", normalized=False)
    l2_store.add(unnorm_embs, pipe.vector_store.chunks)
    l2_dense = DenseRetriever(l2_store, pipe.embedder)
    norm_ablation = {
        "normalized_ip": results[0],
        "unnormalized_l2": eval_retriever("Dense (Unnormalized L2)", l2_dense, answerable, top_k=5),
    }

    payload = {
        "build_info": build_info,
        "index_sizes_kb": {"faiss_index_kb": faiss_size_kb, "chunks_json_kb": chunks_size_kb, "total_kb": round(faiss_size_kb + chunks_size_kb, 2)},
        "vram_stats": pipe.embedder.get_vram_stats(),
        "comparison": results,
        "normalization_ablation": norm_ablation,
    }

    out_file = results_dir / "retrieval_comparison.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved retrieval comparison to: {out_file}")
    for row in results:
        print(
            f"{row['method']:28s} | R@1={row['Recall@1']:.3f} R@3={row['Recall@3']:.3f} R@5={row['Recall@5']:.3f} "
            f"| P@5={row['Precision@5']:.3f} MRR@5={row['MRR@5']:.3f} nDCG@5={row['nDCG@5']:.3f} "
            f"| Hit@5={row['HitRate@5']:.3f} | {row['avg_latency_ms']:.2f} ms"
        )


if __name__ == "__main__":
    main()

"""Experiment 4: Study impact of chunk_size, chunk_overlap, and Top-K on retrieval quality."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.document_loader import load_directory
from src.embeddings import KasyaEmbedder
from src.evaluation import aggregate_retrieval_metrics, is_chunk_relevant
from src.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from src.text_splitter import split_documents
from src.vector_store import FAISSVectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def main() -> None:
    results_dir = PROJECT_ROOT / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    embedder = KasyaEmbedder(
        repo_id="Quakeer444/Kasya-embed-150M",
        local_dir=PROJECT_ROOT / "models" / "kasya-embed-150m",
        device="auto",
        dtype="fp16",
        batch_size=16,
        auto_download=False,
    )
    pages = load_directory(PROJECT_ROOT / "data" / "raw")
    with (PROJECT_ROOT / "data" / "processed" / "test_questions.json").open("r", encoding="utf-8") as f:
        answerable = [q for q in json.load(f) if q["is_answerable"]]

    # 1. Chunk size & overlap sweep
    configs = [
        (300, 50),
        (450, 90),
        (600, 120),
        (800, 160),
        (1000, 200),
    ]
    chunk_results = []
    for cs, co in configs:
        t0 = time.perf_counter()
        chunks = split_documents(pages, chunk_size=cs, chunk_overlap=co, min_chunk_length=60)
        embs = embedder.encode_documents([c.text for c in chunks])
        store = FAISSVectorStore(dim=embedder.embedding_dim, metric="ip", normalized=True)
        store.add(embs, chunks)
        dense = DenseRetriever(store, embedder)
        bm25 = BM25Retriever(chunks)
        hybrid = HybridRetriever(dense, bm25, strategy="rrf", rrf_k=60)
        build_s = round(time.perf_counter() - t0, 3)

        per_q_rel = []
        per_q_total = []
        for q in answerable:
            items = hybrid.search(q["question"], top_k=5)
            rels = [1 if is_chunk_relevant(it.chunk.source, it.chunk.text, q["expected_sources"], q["expected_keywords"]) else 0 for it in items]
            total_rel = sum(1 for c in chunks if is_chunk_relevant(c.source, c.text, q["expected_sources"], q["expected_keywords"]))
            per_q_rel.append(rels)
            per_q_total.append(max(1, total_rel))

        m = aggregate_retrieval_metrics(per_q_rel, per_q_total, ks=(1, 3, 5))
        m.update({"chunk_size": cs, "chunk_overlap": co, "num_chunks": len(chunks), "build_time_s": build_s})
        chunk_results.append(m)
        print(f"chunk=({cs:4d}, {co:3d}) | n={len(chunks):2d} | R@1={m['Recall@1']:.3f} R@3={m['Recall@3']:.3f} R@5={m['Recall@5']:.3f} MRR@5={m['MRR@5']:.3f} Hit@5={m['HitRate@5']:.3f}")

    # 2. Top-K sweep on optimal/baseline (600, 120)
    chunks_base = split_documents(pages, chunk_size=600, chunk_overlap=120, min_chunk_length=60)
    embs_base = embedder.encode_documents([c.text for c in chunks_base])
    store_base = FAISSVectorStore(dim=embedder.embedding_dim, metric="ip", normalized=True)
    store_base.add(embs_base, chunks_base)
    dense_base = DenseRetriever(store_base, embedder)
    bm25_base = BM25Retriever(chunks_base)
    hybrid_base = HybridRetriever(dense_base, bm25_base, strategy="rrf", rrf_k=60)

    topk_results = []
    for k in [1, 2, 3, 4, 5, 7, 10]:
        per_q_rel = []
        per_q_total = []
        for q in answerable:
            items = hybrid_base.search(q["question"], top_k=k)
            rels = [1 if is_chunk_relevant(it.chunk.source, it.chunk.text, q["expected_sources"], q["expected_keywords"]) else 0 for it in items]
            total_rel = sum(1 for c in chunks_base if is_chunk_relevant(c.source, c.text, q["expected_sources"], q["expected_keywords"]))
            per_q_rel.append(rels)
            per_q_total.append(max(1, total_rel))
        m = aggregate_retrieval_metrics(per_q_rel, per_q_total, ks=(k,))
        topk_results.append(
            {
                "top_k": k,
                "Precision@K": m[f"Precision@{k}"],
                "Recall@K": m[f"Recall@{k}"],
                "MRR@K": m[f"MRR@{k}"],
                "nDCG@K": m[f"nDCG@{k}"],
                "HitRate@K": m[f"HitRate@{k}"],
            }
        )
        print(f"Top-K={k:2d} | P@K={m[f'Precision@{k}']:.3f} R@K={m[f'Recall@{k}']:.3f} MRR@K={m[f'MRR@{k}']:.3f} nDCG@K={m[f'nDCG@{k}']:.3f}")

    # 3. Overlap sweep at fixed chunk_size=600
    overlap_results = []
    for ov in [0, 60, 120, 180, 240]:
        chunks_ov = split_documents(pages, chunk_size=600, chunk_overlap=ov, min_chunk_length=60)
        embs_ov = embedder.encode_documents([c.text for c in chunks_ov])
        store_ov = FAISSVectorStore(dim=embedder.embedding_dim, metric="ip", normalized=True)
        store_ov.add(embs_ov, chunks_ov)
        hyb_ov = HybridRetriever(DenseRetriever(store_ov, embedder), BM25Retriever(chunks_ov), strategy="rrf", rrf_k=60)
        per_q_rel = []
        per_q_total = []
        for q in answerable:
            items = hyb_ov.search(q["question"], top_k=5)
            rels = [1 if is_chunk_relevant(it.chunk.source, it.chunk.text, q["expected_sources"], q["expected_keywords"]) else 0 for it in items]
            total_rel = sum(1 for c in chunks_ov if is_chunk_relevant(c.source, c.text, q["expected_sources"], q["expected_keywords"]))
            per_q_rel.append(rels)
            per_q_total.append(max(1, total_rel))
        m = aggregate_retrieval_metrics(per_q_rel, per_q_total, ks=(1, 3, 5))
        m.update({"chunk_size": 600, "chunk_overlap": ov, "num_chunks": len(chunks_ov)})
        overlap_results.append(m)

    payload = {
        "chunk_size_sweep": chunk_results,
        "overlap_sweep": overlap_results,
        "topk_sweep": topk_results,
    }
    out_file = results_dir / "chunk_experiment.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"Saved chunk/Top-K experiment to: {out_file}")


if __name__ == "__main__":
    main()

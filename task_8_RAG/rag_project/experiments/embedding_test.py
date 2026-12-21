"""Experiment 1: Download, verify, benchmark and validate Quakeer444/Kasya-embed-150M."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.embeddings import KasyaEmbedder, download_kasya_model, inspect_hardware

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    results_dir = PROJECT_ROOT / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    model_dir = PROJECT_ROOT / "models" / "kasya-embed-150m"

    hw = inspect_hardware()
    logger.info("Hardware info: %s", json.dumps(hw, ensure_ascii=False))

    # 1. Download (or reuse cached)
    t_dl0 = time.perf_counter()
    downloaded = download_kasya_model("Quakeer444/Kasya-embed-150M", model_dir)
    dl_time_first = round(time.perf_counter() - t_dl0, 3)

    # 2. Verify repeated call does not re-download
    t_dl1 = time.perf_counter()
    download_kasya_model("Quakeer444/Kasya-embed-150M", model_dir)
    dl_time_second = round(time.perf_counter() - t_dl1, 3)

    files_info = []
    total_bytes = 0
    for p in sorted(downloaded.rglob("*")):
        if p.is_file():
            sz = p.stat().st_size
            total_bytes += sz
            files_info.append({"name": str(p.relative_to(downloaded)), "size_mb": round(sz / (1024 ** 2), 2)})

    # 3. Load model on GPU (FP16 if CUDA available)
    embedder = KasyaEmbedder(
        repo_id="Quakeer444/Kasya-embed-150M",
        local_dir=model_dir,
        device="auto",
        dtype="fp16",
        batch_size=16,
        max_seq_length=2048,
        normalize_embeddings=True,
        auto_download=False,
    )

    # Verify config details
    cfg_path = model_dir / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        model_cfg = json.load(f)

    # 4. Generate test Russian embeddings
    queries = [
        "Что такое дескрипционная логика?",
        "Чем отличается модальная логика от классической?",
        "Какой рецепт борща со свёклой?",
    ]
    docs = [
        "Дескрипционные логики представляют собой разрешимые фрагменты логики предикатов первого порядка, служащие основой онтологий OWL 2.",
        "Модальная логика добавляет операторы необходимости и возможности, интерпретируемые на шкалах Крипке с возможными мирами.",
        "Фреймы Минского описывают стереотипные ситуации в виде набора слотов и присоединённых процедур (демонов).",
    ]

    # Warm-up
    _ = embedder.encode_queries(queries[:1])

    t_q = time.perf_counter()
    q_embs = embedder.encode_queries(queries)
    query_latency_ms = round(((time.perf_counter() - t_q) * 1000.0) / len(queries), 2)

    t_d = time.perf_counter()
    d_embs = embedder.encode_documents(docs)
    doc_latency_ms = round(((time.perf_counter() - t_d) * 1000.0) / len(docs), 2)

    # Batch throughput test (32 Russian passages)
    batch_docs = docs * 11  # 33 passages
    t_b = time.perf_counter()
    _ = embedder.encode_documents(batch_docs)
    batch_s = time.perf_counter() - t_b
    throughput_dps = round(len(batch_docs) / batch_s, 2)

    # Check normalization, NaN, Inf
    has_nan = bool(np.isnan(q_embs).any() or np.isnan(d_embs).any())
    has_inf = bool(np.isinf(q_embs).any() or np.isinf(d_embs).any())
    q_norms = [round(float(np.linalg.norm(v)), 6) for v in q_embs]
    d_norms = [round(float(np.linalg.norm(v)), 6) for v in d_embs]

    # Cosine similarity matrix (queries x docs)
    sim_matrix = np.matmul(q_embs, d_embs.T).round(4).tolist()

    # Check prefix effect (query with vs without official prompt)
    q_no_prompt = embedder.encode_documents(queries)
    sim_no_prompt_diag = [round(float(np.dot(q_no_prompt[i], d_embs[i])), 4) for i in range(len(queries))]
    sim_with_prompt_diag = [round(float(np.dot(q_embs[i], d_embs[i])), 4) for i in range(len(queries))]

    vram_stats = embedder.get_vram_stats()
    param_count = sum(p.numel() for p in embedder.model.parameters())

    report = {
        "hardware": hw,
        "repo_id": "Quakeer444/Kasya-embed-150M",
        "local_dir": str(model_dir),
        "download_time_first_s": dl_time_first,
        "download_time_cached_s": dl_time_second,
        "total_size_mb": round(total_bytes / (1024 ** 2), 2),
        "files": files_info,
        "device_used": embedder.device,
        "dtype_used": embedder.active_dtype,
        "load_time_s": embedder.load_time_s,
        "param_count": param_count,
        "embedding_dim": embedder.embedding_dim,
        "config_max_position_embeddings": model_cfg.get("max_position_embeddings"),
        "configured_max_seq_length": embedder.max_seq_length,
        "has_nan": has_nan,
        "has_inf": has_inf,
        "query_l2_norms": q_norms,
        "doc_l2_norms": d_norms,
        "vram_after_load_mb": embedder.vram_after_load_mb,
        "vram_stats": vram_stats,
        "single_query_latency_ms": query_latency_ms,
        "single_doc_latency_ms": doc_latency_ms,
        "throughput_docs_per_sec": throughput_dps,
        "queries": queries,
        "docs": docs,
        "similarity_matrix": sim_matrix,
        "sim_diag_with_prompt": sim_with_prompt_diag,
        "sim_diag_without_prompt": sim_no_prompt_diag,
    }

    out_file = results_dir / "embedding_test.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"Saved embedding verification report to: {out_file}")
    print(f"Device: {embedder.device} ({embedder.active_dtype}) | Dim: {embedder.embedding_dim} | Params: {param_count:,}")
    print(f"VRAM peak: {vram_stats['peak_mb']} MB | Throughput: {throughput_dps} docs/s | Query latency: {query_latency_ms} ms")
    print(f"NaN: {has_nan} | Inf: {has_inf} | Norms(q): {q_norms}")
    print(f"Sim diag (with prompt): {sim_with_prompt_diag} | (without prompt): {sim_no_prompt_diag}")


if __name__ == "__main__":
    main()

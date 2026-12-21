"""Kasya-embed-150M embedding wrapper with automatic download, CUDA/FP16 optimization and OOM backoff."""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


DEFAULT_REPO_ID = "Quakeer444/Kasya-embed-150M"
DEFAULT_LOCAL_DIR = "models/kasya-embed-150m"
DEFAULT_QUERY_PROMPT = "Instruct: Given a query, retrieve relevant passages\nQuery: "


def inspect_hardware() -> Dict:
    """Return GPU/CUDA/PyTorch runtime diagnostics."""
    info = {
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": torch.version.cuda,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "gpu_name": None,
        "vram_total_mb": None,
        "vram_free_mb": None,
        "bf16_supported": False,
    }
    if info["cuda_available"]:
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        info["gpu_name"] = props.name
        info["vram_total_mb"] = round(total_b / (1024 ** 2), 1)
        info["vram_free_mb"] = round(free_b / (1024 ** 2), 1)
        info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    return info


def download_kasya_model(
    repo_id: str = DEFAULT_REPO_ID,
    local_dir: str | Path = DEFAULT_LOCAL_DIR,
    ignore_patterns: Optional[List[str]] = None,
) -> Path:
    """Download Quakeer444/Kasya-embed-150M if not already present locally."""
    target = Path(local_dir)
    target.mkdir(parents=True, exist_ok=True)
    # Check if essential files already exist so repeated runs do not re-download
    required = ["config.json", "modules.json", "config_sentence_transformers.json"]
    has_weights = (target / "model.safetensors").exists() or (target / "model.fp16.safetensors").exists()
    if has_weights and all((target / f).exists() for f in required):
        logger.info("Kasya-embed-150M already present at '%s' — skipping download.", target)
        return target

    # Avoid downloading duplicate large ONNX files unless requested
    patterns = ignore_patterns if ignore_patterns is not None else ["onnx/*"]
    logger.info("Downloading '%s' to '%s' ...", repo_id, target)
    downloaded_path = snapshot_download(
        repo_id=repo_id,
        local_dir=str(target),
        ignore_patterns=patterns,
    )
    logger.info("Model downloaded to: %s", downloaded_path)
    return Path(downloaded_path)


class KasyaEmbedder:
    """Single-model wrapper around Quakeer444/Kasya-embed-150M optimized for RTX 4060 8 GB."""

    def __init__(
        self,
        repo_id: str = DEFAULT_REPO_ID,
        local_dir: str | Path = DEFAULT_LOCAL_DIR,
        device: str = "auto",
        dtype: str = "fp16",
        batch_size: int = 16,
        max_seq_length: int = 2048,
        normalize_embeddings: bool = True,
        query_prompt: str = DEFAULT_QUERY_PROMPT,
        document_prompt: str = "",
        auto_download: bool = True,
    ) -> None:
        self.repo_id = repo_id
        self.local_dir = Path(local_dir)
        self.requested_dtype = dtype.lower()
        self.batch_size = max(1, int(batch_size))
        self.max_seq_length = int(max_seq_length)
        self.normalize_embeddings = bool(normalize_embeddings)
        self.query_prompt = query_prompt
        self.document_prompt = document_prompt
        self.hw = inspect_hardware()

        if device == "auto":
            self.device = "cuda" if self.hw["cuda_available"] else "cpu"
        else:
            self.device = device
            if self.device == "cuda" and not self.hw["cuda_available"]:
                logger.warning("CUDA requested but unavailable; falling back to CPU.")
                self.device = "cpu"

        if auto_download:
            download_kasya_model(repo_id=self.repo_id, local_dir=self.local_dir)

        if not self.local_dir.exists():
            raise FileNotFoundError(f"Model directory does not exist: {self.local_dir}")

        self.load_time_s = 0.0
        self.vram_after_load_mb = 0.0
        self.model = self._load_model()
        self.embedding_dim = int(self.model.get_sentence_embedding_dimension())
        self.model.max_seq_length = self.max_seq_length

    def _load_model(self) -> SentenceTransformer:
        if self.device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

        t0 = time.perf_counter()
        model = SentenceTransformer(str(self.local_dir), device=self.device)
        if self.device == "cuda":
            if self.requested_dtype == "fp16":
                model.half()
                self.active_dtype = "fp16"
            elif self.requested_dtype == "bf16" and self.hw.get("bf16_supported"):
                model.bfloat16()
                self.active_dtype = "bf16"
            else:
                self.active_dtype = "fp32"
            torch.cuda.synchronize()
            self.vram_after_load_mb = round(torch.cuda.memory_allocated() / (1024 ** 2), 2)
        else:
            self.active_dtype = "fp32"
            self.vram_after_load_mb = 0.0
        self.load_time_s = round(time.perf_counter() - t0, 3)

        logger.info(
            "Loaded Kasya-embed-150M on device=%s dtype=%s dim=%d max_len=%d in %.2fs (VRAM alloc=%.1f MB)",
            self.device,
            self.active_dtype,
            model.get_sentence_embedding_dimension(),
            self.max_seq_length,
            self.load_time_s,
            self.vram_after_load_mb,
        )
        return model

    def _encode_with_backoff(self, texts: Sequence[str], prompt: str = "", normalize: Optional[bool] = None) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)

        do_norm = self.normalize_embeddings if normalize is None else normalize
        bs = self.batch_size
        while bs >= 1:
            try:
                with torch.inference_mode():
                    embs = self.model.encode(
                        list(texts),
                        batch_size=bs,
                        prompt=prompt if prompt else None,
                        normalize_embeddings=do_norm,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                embs = np.asarray(embs, dtype=np.float32)
                if not np.isfinite(embs).all():
                    raise ValueError("Generated embeddings contain NaN or Inf values.")
                return embs
            except torch.cuda.OutOfMemoryError:
                logger.warning("CUDA OOM with batch_size=%d; halving batch size.", bs)
                if self.device == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                if bs == 1:
                    logger.warning("CUDA OOM even at batch_size=1; falling back to CPU.")
                    self.model.to("cpu").float()
                    self.device = "cpu"
                    self.active_dtype = "fp32"
                    with torch.inference_mode():
                        embs = self.model.encode(
                            list(texts),
                            batch_size=4,
                            prompt=prompt if prompt else None,
                            normalize_embeddings=do_norm,
                            convert_to_numpy=True,
                            show_progress_bar=False,
                        )
                    return np.asarray(embs, dtype=np.float32)
                bs = max(1, bs // 2)
        raise RuntimeError("Failed to encode texts.")

    def encode_documents(self, texts: Sequence[str], normalize: Optional[bool] = None) -> np.ndarray:
        """Encode retrieval documents/passages (no prompt per Kasya model card)."""
        return self._encode_with_backoff(texts, prompt=self.document_prompt, normalize=normalize)

    def encode_queries(self, texts: Sequence[str], normalize: Optional[bool] = None) -> np.ndarray:
        """Encode retrieval queries using the official Kasya instruction prompt."""
        return self._encode_with_backoff(texts, prompt=self.query_prompt, normalize=normalize)

    def encode_query(self, text: str, normalize: Optional[bool] = None) -> np.ndarray:
        return self.encode_queries([text], normalize=normalize)[0]

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        va = np.asarray(a, dtype=np.float32).ravel()
        vb = np.asarray(b, dtype=np.float32).ravel()
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom == 0.0:
            return 0.0
        return float(np.dot(va, vb) / denom)

    def get_vram_stats(self) -> Dict[str, float]:
        if self.device != "cuda" or not torch.cuda.is_available():
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0}
        return {
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved() / (1024 ** 2), 2),
            "peak_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
        }

    def release(self) -> None:
        """Free GPU memory before loading a separate LLM."""
        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

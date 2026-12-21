"""Answer generation backends: local quantized LLM (Transformers / llama.cpp) and strictly grounded extractive fallback."""

from __future__ import annotations

import logging
import re
from typing import List, Optional, Sequence

from .retrieval import RetrievedItem, tokenize_ru

logger = logging.getLogger(__name__)

REQUIRED_SYSTEM_PROMPT = (
    "Ты — система ответов по базе знаний. Используй исключительно предоставленный контекст. "
    "Не используй внешние знания для дополнения отсутствующей информации. "
    'Если ответ не подтверждается контекстом, ответь строго: "Не знаю". '
    "Не выдумывай факты, цитаты и источники. "
    "Для каждого существенного утверждения указывай документ и страницу, из которых получена информация."
)


def format_context(items: Sequence[RetrievedItem], max_chars: int = 4500) -> str:
    """Format retrieved chunks with explicit source and page labels."""
    blocks: List[str] = []
    used = 0
    for idx, it in enumerate(items, start=1):
        header = f"[Источник {idx}: {it.chunk.source}, стр. {it.chunk.page}, score={it.dense_score:.3f}]"
        block = f"{header}\n{it.chunk.text.strip()}"
        if used + len(block) > max_chars and blocks:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if len(p.strip()) >= 20]


class GroundedExtractiveGenerator:
    """Deterministic, zero-hallucination extractive answer builder with exact source citations.

    Used when no local LLM weights are loaded or when strictly extractive answers
    are preferred for reproducible RAG evaluation.
    """

    def __init__(self, max_sentences: int = 4, abstention_text: str = "Не знаю") -> None:
        self.max_sentences = max_sentences
        self.abstention_text = abstention_text

    def generate(self, query: str, items: Sequence[RetrievedItem]) -> str:
        if not items:
            return self.abstention_text
        q_tokens = set(tokenize_ru(query))
        scored_sentences = []
        seen = set()

        for it in items:
            for sent in _split_sentences(it.chunk.text):
                norm_key = re.sub(r"\s+", " ", sent.lower())[:100]
                if norm_key in seen:
                    continue
                seen.add(norm_key)
                s_tokens = set(tokenize_ru(sent))
                overlap = (len(q_tokens & s_tokens) / len(q_tokens)) if q_tokens else 0.0
                rank_bonus = 1.0 / (it.rank + 1.0) if it.rank > 0 else 0.25
                score = 0.65 * overlap + 0.35 * max(0.0, it.dense_score) + 0.1 * rank_bonus
                scored_sentences.append((score, overlap, sent, it.chunk.source, it.chunk.page))

        if not scored_sentences:
            return self.abstention_text

        scored_sentences.sort(key=lambda x: x[0], reverse=True)
        # Keep top grounded sentences that actually relate to the query or top chunk
        selected = scored_sentences[: self.max_sentences]
        lines = []
        for _, _, sent, src, page in selected:
            clean_s = sent.rstrip()
            if not clean_s.endswith((".", "!", "?")):
                clean_s += "."
            lines.append(f"{clean_s} (Источник: {src}, стр. {page})")
        return "\n".join(lines)


class AnswerGenerator:
    """Unified generator supporting extractive, HF 4-bit Transformers, and llama.cpp GGUF backends."""

    def __init__(
        self,
        backend: str = "extractive",
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        gguf_path: Optional[str] = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 320,
        temperature: float = 0.0,
        system_prompt: str = REQUIRED_SYSTEM_PROMPT,
        abstention_text: str = "Не знаю",
    ) -> None:
        self.backend = backend.lower()
        self.model_id = model_id
        self.gguf_path = gguf_path
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.system_prompt = system_prompt
        self.abstention_text = abstention_text
        self.extractive = GroundedExtractiveGenerator(abstention_text=abstention_text)
        self._llm = None
        self._tokenizer = None

        if self.backend == "transformers":
            self._init_transformers()
        elif self.backend == "llama_cpp":
            self._init_llama_cpp()
        else:
            self.backend = "extractive"

    def _init_transformers(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            kwargs = {"device_map": "auto"}
            if self.load_in_4bit and torch.cuda.is_available():
                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            elif torch.cuda.is_available():
                kwargs["torch_dtype"] = torch.float16
            else:
                kwargs["torch_dtype"] = torch.float32

            logger.info("Loading local LLM '%s' (4bit=%s)...", self.model_id, self.load_in_4bit)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._llm = AutoModelForCausalLM.from_pretrained(self.model_id, **kwargs)
            self._llm.eval()
        except Exception as exc:
            logger.warning("Failed to load Transformers LLM (%s); using extractive backend.", exc)
            self.backend = "extractive"

    def _init_llama_cpp(self) -> None:
        try:
            from llama_cpp import Llama

            if not self.gguf_path:
                raise ValueError("gguf_path must be set for llama_cpp backend")
            logger.info("Loading GGUF LLM '%s' via llama.cpp...", self.gguf_path)
            self._llm = Llama(
                model_path=self.gguf_path,
                n_ctx=4096,
                n_gpu_layers=-1,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("Failed to load llama.cpp LLM (%s); using extractive backend.", exc)
            self.backend = "extractive"

    def generate(self, query: str, items: Sequence[RetrievedItem]) -> str:
        if not items:
            return self.abstention_text
        if self.backend == "extractive":
            return self.extractive.generate(query, items)

        context = format_context(items)
        user_msg = (
            f"Контекст из базы знаний:\n{context}\n\n"
            f"Вопрос пользователя: {query}\n\n"
            "Сформулируй точный ответ строго по контексту, указывая документ и страницу. "
            'Если ответа в контексте нет, ответь строго: "Не знаю".'
        )

        if self.backend == "transformers" and self._llm is not None and self._tokenizer is not None:
            import torch

            messages = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_msg},
            ]
            prompt = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self._tokenizer(prompt, return_tensors="pt").to(self._llm.device)
            with torch.inference_mode():
                output_ids = self._llm.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=self.temperature > 0.0,
                    temperature=self.temperature if self.temperature > 0.0 else None,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            gen_ids = output_ids[0][inputs["input_ids"].shape[1] :]
            return self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if self.backend == "llama_cpp" and self._llm is not None:
            resp = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": user_msg},
                ],
                temperature=self.temperature,
                max_tokens=self.max_new_tokens,
            )
            return resp["choices"][0]["message"]["content"].strip()

        return self.extractive.generate(query, items)

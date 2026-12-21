"""Multi-level hallucination guard and abstention ('Не знаю') decision engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

from .retrieval import RetrievedItem, tokenize_ru

logger = logging.getLogger(__name__)


@dataclass
class GuardDecision:
    """Structured result of multi-level evidence verification."""

    should_answer: bool
    reason: str
    abstention_text: str = "Не знаю"
    top_similarity: float = 0.0
    mean_top_similarity: float = 0.0
    lexical_overlap: float = 0.0
    context_chars: int = 0
    answer_grounding: float = 0.0
    checks: Dict[str, bool] = field(default_factory=dict)


class HallucinationGuard:
    """Five-stage verification guard to prevent unsupported or fabricated answers.

    Stages:
      1. Cosine similarity check (top-1 and mean top-k).
      2. Chunk relevance check (lexical/key-term overlap with retrieved passages).
      3. Context sufficiency check (minimum evidence text length and non-empty chunks).
      4. Answer-to-evidence grounding check (post-generation verification).
      5. Final answer-or-abstain decision returning strict "Не знаю" on failure.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.45,
        min_mean_top_similarity: float = 0.32,
        min_context_chars: int = 80,
        min_lexical_overlap: float = 0.12,
        min_answer_grounding: float = 0.20,
        abstention_text: str = "Не знаю",
    ) -> None:
        self.similarity_threshold = float(similarity_threshold)
        self.min_mean_top_similarity = float(min_mean_top_similarity)
        self.min_context_chars = int(min_context_chars)
        self.min_lexical_overlap = float(min_lexical_overlap)
        self.min_answer_grounding = float(min_answer_grounding)
        self.abstention_text = abstention_text

    @staticmethod
    def compute_lexical_overlap(query: str, items: Sequence[RetrievedItem]) -> float:
        q_tokens = set(tokenize_ru(query))
        if not q_tokens or not items:
            return 0.0
        context_tokens = set()
        for it in items:
            context_tokens.update(tokenize_ru(it.chunk.text))
        return float(len(q_tokens & context_tokens)) / float(len(q_tokens))

    @staticmethod
    def compute_answer_grounding(answer: str, items: Sequence[RetrievedItem]) -> float:
        """Fraction of content tokens in the generated answer present in retrieved context."""
        a_tokens = set(tokenize_ru(answer))
        if not a_tokens or not items:
            return 0.0
        ctx_tokens = set()
        for it in items:
            ctx_tokens.update(tokenize_ru(it.chunk.text))
            ctx_tokens.update(tokenize_ru(it.chunk.source))
        return float(len(a_tokens & ctx_tokens)) / float(len(a_tokens))

    def check_retrieval(self, query: str, items: Sequence[RetrievedItem]) -> GuardDecision:
        """Run stages 1-3 before LLM generation."""
        if not items:
            return GuardDecision(
                should_answer=False,
                reason="Не найдено ни одного релевантного фрагмента в базе знаний.",
                abstention_text=self.abstention_text,
                checks={
                    "level1_cosine_top1": False,
                    "level1_cosine_mean": False,
                    "level2_chunk_relevance": False,
                    "level3_context_sufficiency": False,
                },
            )

        top_sims = [float(it.dense_score) for it in items]
        top1_sim = max(top_sims)
        mean_sim = sum(top_sims) / len(top_sims)
        ctx_chars = sum(len(it.chunk.text.strip()) for it in items)
        overlap = self.compute_lexical_overlap(query, items)

        c1_top = top1_sim >= self.similarity_threshold
        c1_mean = mean_sim >= self.min_mean_top_similarity
        c2_rel = overlap >= self.min_lexical_overlap
        c3_ctx = ctx_chars >= self.min_context_chars

        checks = {
            "level1_cosine_top1": c1_top,
            "level1_cosine_mean": c1_mean,
            "level2_chunk_relevance": c2_rel,
            "level3_context_sufficiency": c3_ctx,
        }

        if not c1_top:
            reason = f"Недостаточное косинусное сходство top-1 ({top1_sim:.3f} < {self.similarity_threshold:.3f})."
            should = False
        elif not c3_ctx:
            reason = f"Недостаточный объём найденного контекста ({ctx_chars} < {self.min_context_chars} символов)."
            should = False
        elif not c2_rel and top1_sim < self.similarity_threshold + 0.12:
            # Allow pure semantic paraphrase if similarity is very high; otherwise reject low lexical overlap
            reason = f"Низкая релевантность найденных чанков (лексическое перекрытие {overlap:.3f} < {self.min_lexical_overlap:.3f})."
            should = False
        elif not c1_mean and top1_sim < self.similarity_threshold + 0.08:
            reason = f"Низкое среднее косинусное сходство контекста ({mean_sim:.3f} < {self.min_mean_top_similarity:.3f})."
            should = False
        else:
            reason = "Контекст прошёл проверки достаточности и релевантности."
            should = True

        return GuardDecision(
            should_answer=should,
            reason=reason,
            abstention_text=self.abstention_text,
            top_similarity=round(top1_sim, 4),
            mean_top_similarity=round(mean_sim, 4),
            lexical_overlap=round(overlap, 4),
            context_chars=ctx_chars,
            checks=checks,
        )

    def verify_answer(self, answer: str, items: Sequence[RetrievedItem], pre_decision: GuardDecision) -> GuardDecision:
        """Run stages 4-5 after answer generation."""
        if not pre_decision.should_answer:
            checks = dict(pre_decision.checks)
            checks["level4_answer_grounding"] = False
            return GuardDecision(
                should_answer=False,
                reason=pre_decision.reason,
                abstention_text=self.abstention_text,
                top_similarity=pre_decision.top_similarity,
                mean_top_similarity=pre_decision.mean_top_similarity,
                lexical_overlap=pre_decision.lexical_overlap,
                context_chars=pre_decision.context_chars,
                answer_grounding=0.0,
                checks=checks,
            )

        cleaned = (answer or "").strip()
        if not cleaned or cleaned.lower().rstrip(".!") == self.abstention_text.lower():
            checks = dict(pre_decision.checks)
            checks["level4_answer_grounding"] = True
            return GuardDecision(
                should_answer=False,
                reason="Генеративная модель самостоятельно отказалась от ответа (недостаточно доказательств в контексте).",
                abstention_text=self.abstention_text,
                top_similarity=pre_decision.top_similarity,
                mean_top_similarity=pre_decision.mean_top_similarity,
                lexical_overlap=pre_decision.lexical_overlap,
                context_chars=pre_decision.context_chars,
                answer_grounding=0.0,
                checks=checks,
            )

        grounding = self.compute_answer_grounding(cleaned, items)
        c4 = grounding >= self.min_answer_grounding
        checks = dict(pre_decision.checks)
        checks["level4_answer_grounding"] = c4

        if not c4:
            return GuardDecision(
                should_answer=False,
                reason=f"Ответ не подтверждается найденным контекстом (grounding={grounding:.3f} < {self.min_answer_grounding:.3f}).",
                abstention_text=self.abstention_text,
                top_similarity=pre_decision.top_similarity,
                mean_top_similarity=pre_decision.mean_top_similarity,
                lexical_overlap=pre_decision.lexical_overlap,
                context_chars=pre_decision.context_chars,
                answer_grounding=round(grounding, 4),
                checks=checks,
            )

        return GuardDecision(
            should_answer=True,
            reason="Все уровни защиты пройдены; ответ подтверждается источниками.",
            abstention_text=self.abstention_text,
            top_similarity=pre_decision.top_similarity,
            mean_top_similarity=pre_decision.mean_top_similarity,
            lexical_overlap=pre_decision.lexical_overlap,
            context_chars=pre_decision.context_chars,
            answer_grounding=round(grounding, 4),
            checks=checks,
        )

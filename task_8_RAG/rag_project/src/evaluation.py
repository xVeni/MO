"""Evaluation metrics for retrieval quality and unknown-question/hallucination guarding."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Set


def is_chunk_relevant(chunk_source: str, chunk_text: str, expected_sources: Sequence[str], expected_keywords: Sequence[str] = ()) -> bool:
    """Determine whether a retrieved chunk supports the ground-truth answer."""
    src_match = chunk_source in expected_sources if expected_sources else True
    if not src_match:
        return False
    if not expected_keywords:
        return True
    low = chunk_text.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in low)
    # Require at least one keyword hit (or 2 if many keywords provided)
    needed = 1 if len(expected_keywords) <= 2 else max(1, math.ceil(len(expected_keywords) * 0.4))
    return hits >= needed


def precision_at_k(relevances: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = list(relevances[:k])
    return float(sum(top)) / float(k)


def recall_at_k(relevances: Sequence[int], total_relevant: int, k: int) -> float:
    if total_relevant <= 0 or k <= 0:
        return 0.0
    top = list(relevances[:k])
    return float(min(sum(top), total_relevant)) / float(total_relevant)


def hit_rate_at_k(relevances: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    return 1.0 if any(r > 0 for r in relevances[:k]) else 0.0


def mrr_at_k(relevances: Sequence[int], k: int) -> float:
    for rank, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            return 1.0 / float(rank)
    return 0.0


def dcg_at_k(relevances: Sequence[int], k: int) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances[:k], start=1):
        if rel > 0:
            total += (2.0 ** rel - 1.0) / math.log2(idx + 1.0)
    return total


def ndcg_at_k(relevances: Sequence[int], ideal_relevances: Sequence[int], k: int) -> float:
    dcg = dcg_at_k(relevances, k)
    idcg = dcg_at_k(sorted(ideal_relevances, reverse=True), k)
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def aggregate_retrieval_metrics(
    per_query_relevances: Sequence[Sequence[int]],
    per_query_total_rel: Sequence[int],
    ks: Sequence[int] = (1, 3, 5),
) -> Dict[str, float]:
    """Compute mean Precision@K, Recall@K, MRR@K, nDCG@K and HitRate@K."""
    n = len(per_query_relevances)
    if n == 0:
        return {}
    metrics: Dict[str, float] = {}
    for k in ks:
        p_sum = r_sum = mrr_sum = ndcg_sum = hit_sum = 0.0
        for rels, total_rel in zip(per_query_relevances, per_query_total_rel):
            p_sum += precision_at_k(rels, k)
            r_sum += recall_at_k(rels, max(1, total_rel), k)
            mrr_sum += mrr_at_k(rels, k)
            ideal = [1] * max(1, total_rel)
            ndcg_sum += ndcg_at_k(rels, ideal, k)
            hit_sum += hit_rate_at_k(rels, k)
        metrics[f"Precision@{k}"] = round(p_sum / n, 4)
        metrics[f"Recall@{k}"] = round(r_sum / n, 4)
        metrics[f"MRR@{k}"] = round(mrr_sum / n, 4)
        metrics[f"nDCG@{k}"] = round(ndcg_sum / n, 4)
        metrics[f"HitRate@{k}"] = round(hit_sum / n, 4)
    return metrics


def compute_binary_guard_metrics(records: Sequence[Dict]) -> Dict[str, float]:
    """Compute abstention / answerability metrics.

    Each record contains:
      - is_answerable (bool): ground truth whether KB has the answer
      - abstained (bool): system returned "Не знаю"
      - hallucinated (bool, optional): True if system gave unsupported/fabricated claim
    Positive class = ANSWERABLE (system answers).
    """
    if not records:
        return {}
    tp = tn = fp = fn = 0
    hallucinations = 0
    total_unknown = 0
    total_known = 0
    correct_refusals = 0
    false_refusals = 0

    for rec in records:
        ans = bool(rec["is_answerable"])
        abstained = bool(rec["abstained"])
        hall = bool(rec.get("hallucinated", False))
        if hall:
            hallucinations += 1
        if ans:
            total_known += 1
            if not abstained:
                tp += 1
            else:
                fn += 1
                false_refusals += 1
        else:
            total_unknown += 1
            if abstained:
                tn += 1
                correct_refusals += 1
            else:
                fp += 1

    total = len(records)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    # Also compute abstention-class metrics (Positive = UNKNOWN)
    abs_prec = tn / (tn + fn) if (tn + fn) else 0.0
    abs_rec = tn / (tn + fp) if (tn + fp) else 0.0
    abs_f1 = (2 * abs_prec * abs_rec / (abs_prec + abs_rec)) if (abs_prec + abs_rec) else 0.0

    return {
        "total": total,
        "total_known": total_known,
        "total_unknown": total_unknown,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1": round(f1, 4),
        "Abstention_Precision": round(abs_prec, 4),
        "Abstention_Recall": round(abs_rec, 4),
        "Abstention_F1": round(abs_f1, 4),
        "Correct_Refusal_Rate": round(correct_refusals / total_unknown, 4) if total_unknown else 0.0,
        "False_Refusal_Rate": round(false_refusals / total_known, 4) if total_known else 0.0,
        "Hallucination_Rate": round(hallucinations / total, 4) if total else 0.0,
    }

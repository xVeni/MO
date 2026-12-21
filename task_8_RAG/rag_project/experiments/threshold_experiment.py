"""Experiment 3: Tune cosine similarity threshold on validation split, then evaluate on held-out test split."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import compute_binary_guard_metrics
from src.hallucination_guard import HallucinationGuard
from src.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")


def evaluate_threshold(pipe: RAGPipeline, questions: list, threshold: float, method: str = "hybrid") -> tuple[dict, list]:
    guard = HallucinationGuard(
        similarity_threshold=threshold,
        min_mean_top_similarity=max(0.0, threshold - 0.13),
        min_context_chars=80,
        min_lexical_overlap=0.10,
        min_answer_grounding=0.20,
        abstention_text="Не знаю",
    )
    records = []
    details = []
    for q in questions:
        items = pipe.retrieve(q["question"], method=method, top_k=5)
        pre = guard.check_retrieval(q["question"], items)
        if pre.should_answer:
            ans = pipe.generator.generate(q["question"], items)
            fin = guard.verify_answer(ans, items, pre)
            abstained = not fin.should_answer
            final_ans = ans if not abstained else "Не знаю"
        else:
            fin = guard.verify_answer("", items, pre)
            abstained = True
            final_ans = "Не знаю"

        # Hallucination definition in this experiment:
        # 1) Answering an out-of-KB (unanswerable) question with fabricated/irrelevant content, OR
        # 2) Returning an answer whose grounding ratio in retrieved context falls below threshold.
        hallucinated = (not q["is_answerable"] and not abstained) or (
            not abstained and fin.answer_grounding < guard.min_answer_grounding
        )
        records.append(
            {
                "id": q["id"],
                "is_answerable": q["is_answerable"],
                "abstained": abstained,
                "hallucinated": hallucinated,
            }
        )
        details.append(
            {
                "id": q["id"],
                "question": q["question"],
                "is_answerable": q["is_answerable"],
                "abstained": abstained,
                "hallucinated": hallucinated,
                "top1_similarity": fin.top_similarity,
                "mean_similarity": fin.mean_top_similarity,
                "lexical_overlap": fin.lexical_overlap,
                "answer_grounding": fin.answer_grounding,
                "reason": fin.reason,
                "answer": final_ans[:300],
            }
        )
    metrics = compute_binary_guard_metrics(records)
    metrics["threshold"] = round(float(threshold), 3)
    return metrics, details


def main() -> None:
    results_dir = PROJECT_ROOT / "reports" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    pipe = RAGPipeline(config_path="config.yaml", project_root=PROJECT_ROOT)
    pipe.build_index(force_rebuild=False)

    with (PROJECT_ROOT / "data" / "processed" / "val_questions.json").open("r", encoding="utf-8") as f:
        val_q = json.load(f)
    with (PROJECT_ROOT / "data" / "processed" / "test_questions.json").open("r", encoding="utf-8") as f:
        test_q = json.load(f)

    # Sweep thresholds strictly on VALIDATION set (no test leakage!)
    thresholds = [round(float(t), 2) for t in np.arange(0.25, 0.76, 0.05)]
    val_curve = []
    for thr in thresholds:
        m, _ = evaluate_threshold(pipe, val_q, thr, method="hybrid")
        val_curve.append(m)

    # Pick optimal threshold by balanced objective: max F1, tie-break by Correct Refusal Rate and lowest False Refusal Rate
    best_val = max(
        val_curve,
        key=lambda r: (r["F1"], r["Correct_Refusal_Rate"], r["Accuracy"], -abs(r["threshold"] - 0.45)),
    )
    opt_thr = best_val["threshold"]

    # Evaluate selected threshold ONCE on held-out TEST set
    test_metrics, test_details = evaluate_threshold(pipe, test_q, opt_thr, method="hybrid")

    # Also record test curve strictly for post-hoc analytical plotting (NOT used for selection!)
    test_curve_posthoc = []
    for thr in thresholds:
        m, _ = evaluate_threshold(pipe, test_q, thr, method="hybrid")
        test_curve_posthoc.append(m)

    # Score distribution summary (known vs unknown) on test set
    known_sims = [d["top1_similarity"] for d in test_details if d["is_answerable"]]
    unknown_sims = [d["top1_similarity"] for d in test_details if not d["is_answerable"]]

    payload = {
        "optimal_threshold_from_val": opt_thr,
        "val_metrics_at_optimal": best_val,
        "val_curve": val_curve,
        "test_metrics_at_optimal": test_metrics,
        "test_details_at_optimal": test_details,
        "test_curve_posthoc_only": test_curve_posthoc,
        "similarity_distributions": {
            "test_known_min": round(min(known_sims), 4),
            "test_known_mean": round(sum(known_sims) / len(known_sims), 4),
            "test_known_max": round(max(known_sims), 4),
            "test_unknown_min": round(min(unknown_sims), 4),
            "test_unknown_mean": round(sum(unknown_sims) / len(unknown_sims), 4),
            "test_unknown_max": round(max(unknown_sims), 4),
        },
    }

    out_file = results_dir / "threshold_experiment.json"
    with out_file.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"Saved threshold experiment to: {out_file}")
    print(f"Optimal threshold (selected on VAL only): {opt_thr:.2f}")
    print(f"VAL  @ {opt_thr:.2f}: Acc={best_val['Accuracy']:.3f} P={best_val['Precision']:.3f} R={best_val['Recall']:.3f} F1={best_val['F1']:.3f} CRR={best_val['Correct_Refusal_Rate']:.3f} FRR={best_val['False_Refusal_Rate']:.3f}")
    print(f"TEST @ {opt_thr:.2f}: Acc={test_metrics['Accuracy']:.3f} P={test_metrics['Precision']:.3f} R={test_metrics['Recall']:.3f} F1={test_metrics['F1']:.3f} CRR={test_metrics['Correct_Refusal_Rate']:.3f} FRR={test_metrics['False_Refusal_Rate']:.3f} Hall={test_metrics['Hallucination_Rate']:.3f}")
    print(f"Test cosine sims — Known: {min(known_sims):.3f}..{max(known_sims):.3f} (mean {sum(known_sims)/len(known_sims):.3f}) | Unknown: {min(unknown_sims):.3f}..{max(unknown_sims):.3f} (mean {sum(unknown_sims)/len(unknown_sims):.3f})")


if __name__ == "__main__":
    main()

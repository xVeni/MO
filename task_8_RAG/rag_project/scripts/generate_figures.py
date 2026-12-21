"""Generate publication-quality charts from actual experimental JSON results."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = PROJECT_ROOT / "reports" / "results"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["figure.dpi"] = 160


def plot_retrieval_comparison() -> None:
    data = json.loads((RES_DIR / "retrieval_comparison.json").read_text(encoding="utf-8"))
    rows = data["comparison"]
    methods = [r["method"] for r in rows]
    metrics = ["Recall@1", "Recall@3", "Recall@5", "MRR@5", "nDCG@5", "HitRate@5"]

    x = np.arange(len(metrics))
    width = 0.16
    fig, ax = plt.subplots(figsize=(11, 5.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"]

    for idx, row in enumerate(rows):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (idx - len(rows) / 2 + 0.5) * width, vals, width, label=row["method"], color=colors[idx % len(colors)])
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение методов поиска (собственный эксперимент, тестовый набор n=18)")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_retrieval_comparison.png")
    plt.close(fig)


def plot_chunk_experiment() -> None:
    data = json.loads((RES_DIR / "chunk_experiment.json").read_text(encoding="utf-8"))
    rows = data["chunk_size_sweep"]
    sizes = [r["chunk_size"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, label, marker in [
        ("Recall@1", "Recall@1", "o"),
        ("Recall@3", "Recall@3", "s"),
        ("Recall@5", "Recall@5", "^"),
        ("MRR@5", "MRR@5", "D"),
        ("nDCG@5", "nDCG@5", "v"),
    ]:
        ax.plot(sizes, [r[key] for r in rows], marker=marker, linewidth=2, markersize=6, label=label)

    ax.set_xlabel("Размер чанка (символы)")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(sizes)
    ax.set_title("Влияние размера чанка на качество Hybrid Search (RRF)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_chunk_size_recall.png")
    plt.close(fig)


def plot_topk_experiment() -> None:
    data = json.loads((RES_DIR / "chunk_experiment.json").read_text(encoding="utf-8"))
    rows = data["topk_sweep"]
    ks = [r["top_k"] for r in rows]

    fig, ax = plt.subplots(figsize=(9, 5))
    for key, label, marker in [
        ("MRR@K", "MRR@K", "D"),
        ("nDCG@K", "nDCG@K", "^"),
        ("Recall@K", "Recall@K", "o"),
        ("Precision@K", "Precision@K", "s"),
    ]:
        ax.plot(ks, [r[key] for r in rows], marker=marker, linewidth=2, markersize=6, label=label)

    ax.set_xlabel("Top-K возвращаемых фрагментов")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(0, 1.08)
    ax.set_xticks(ks)
    ax.set_title("Зависимость метрик качества от параметра Top-K (chunk=600, overlap=120)")
    ax.legend(loc="center right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_topk_mrr.png")
    plt.close(fig)


def plot_threshold_experiment() -> None:
    data = json.loads((RES_DIR / "threshold_experiment.json").read_text(encoding="utf-8"))
    val_rows = data["val_curve"]
    opt_thr = data["optimal_threshold_from_val"]
    thrs = [r["threshold"] for r in val_rows]

    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.plot(thrs, [r["F1"] for r in val_rows], marker="o", linewidth=2.2, label="F1-score (VAL)")
    ax.plot(thrs, [r["Accuracy"] for r in val_rows], marker="s", linewidth=2.0, label="Accuracy (VAL)")
    ax.plot(thrs, [r["Correct_Refusal_Rate"] for r in val_rows], marker="^", linewidth=1.8, linestyle="--", label="Correct Refusal Rate (VAL)")
    ax.plot(thrs, [r["False_Refusal_Rate"] for r in val_rows], marker="v", linewidth=1.8, linestyle=":", label="False Refusal Rate (VAL)")
    ax.axvline(opt_thr, color="crimson", linestyle="--", linewidth=1.6, label=f"Выбранный порог (VAL): {opt_thr:.2f}")

    ax.set_xlabel("Порог cosine similarity")
    ax.set_ylabel("Значение метрики")
    ax.set_ylim(-0.02, 1.08)
    ax.set_title("Подбор порога cosine similarity на валидационной выборке (без утечки test)")
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_threshold_f1.png")
    plt.close(fig)


def plot_latency() -> None:
    data = json.loads((RES_DIR / "retrieval_comparison.json").read_text(encoding="utf-8"))
    rows = data["comparison"]
    methods = [r["method"] for r in rows]
    avgs = [r["avg_latency_ms"] for r in rows]
    meds = [r["median_latency_ms"] for r in rows]

    y = np.arange(len(methods))
    h = 0.35
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    b1 = ax.barh(y + h / 2, avgs, h, label="Среднее время (мс)", color="#2b6cb0")
    b2 = ax.barh(y - h / 2, meds, h, label="Медианное время (мс)", color="#63b3ed")
    for b in list(b1) + list(b2):
        w = b.get_width()
        ax.text(w + max(avgs) * 0.015, b.get_y() + b.get_height() / 2, f"{w:.2f} мс", va="center", fontsize=8)

    ax.set_yticks(y)
    ax.set_yticklabels(methods, fontsize=9)
    ax.set_xlabel("Время поиска на запрос (мс)")
    ax.set_title("Сравнение скорости поиска (RTX 4060 / локальный запуск)")
    ax.legend(loc="lower right", fontsize=9)
    ax.set_xlim(0, max(avgs) * 1.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_search_latency.png")
    plt.close(fig)


def plot_published_benchmarks() -> None:
    # Strictly verified published numbers from official model cards
    # Series A: MTEB(rus, v1.1) — single stack scored by Kasya-embed-150M author (Nov 2026)
    models_v11 = ["Kasya-embed-150M\n(150M)", "FRIDA\n(823M)", "Giga-Emb-480M\n(484M)", "komaru_emb\n(128M)", "BERTA\n(128M)"]
    mean_task = [73.37, 71.03, 70.97, 70.92, 69.02]
    retrieval_3 = [77.44, 77.12, 76.08, 73.26, 73.96]

    # Series B: MTEB-rus — table from deepvk/USER2-base model card
    models_u2 = ["multilingual-e5\nlarge-instruct (560M)", "jina-emb-v3\n(572M)", "USER-bge-m3\n(359M)", "USER2-base\n(149M)", "multilingual-e5\nbase (278M)"]
    u2_mean = [65.00, 63.45, 62.80, 61.12, 58.34]
    u2_ret = [68.23, 71.99, 73.63, 66.90, 67.14]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    x1 = np.arange(len(models_v11))
    w = 0.36
    b1a = ax1.bar(x1 - w / 2, mean_task, w, label="Mean (Task, 23 задачи)", color="#2b6cb0")
    b1b = ax1.bar(x1 + w / 2, retrieval_3, w, label="Retrieval (3 задачи)", color="#38a169")
    for b in list(b1a) + list(b1b):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(models_v11, fontsize=8)
    ax1.set_ylim(60, 82)
    ax1.set_ylabel("Балл")
    ax1.set_title("Опубликовано: MTEB(rus, v1.1)\n(источник: model card Kasya-embed-150M)")
    ax1.legend(loc="lower left", fontsize=8)

    x2 = np.arange(len(models_u2))
    b2a = ax2.bar(x2 - w / 2, u2_mean, w, label="Mean (Task)", color="#805ad5")
    b2b = ax2.bar(x2 + w / 2, u2_ret, w, label="Retrieval", color="#dd6b20")
    for b in list(b2a) + list(b2b):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.35, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.5)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(models_u2, fontsize=8)
    ax2.set_ylim(50, 79)
    ax2.set_ylabel("Балл")
    ax2.set_title("Опубликовано: MTEB-rus\n(источник: model card deepvk/USER2-base)")
    ax2.legend(loc="lower left", fontsize=8)

    fig.suptitle("Сравнение моделей по опубликованным бенчмаркам (НЕ сопоставлять шкалы напрямую!)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_published_benchmarks.png")
    plt.close(fig)


def main() -> None:
    plot_retrieval_comparison()
    plot_chunk_experiment()
    plot_topk_experiment()
    plot_threshold_experiment()
    plot_latency()
    plot_published_benchmarks()
    print(f"Generated 6 figures in: {FIG_DIR}")


if __name__ == "__main__":
    main()

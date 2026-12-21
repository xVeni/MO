"""Streamlit web interface for the Russian RAG system ('Современная логика и представление знаний')."""

from __future__ import annotations

import logging
from pathlib import Path

import streamlit as st

from src.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"

st.set_page_config(
    page_title="RAG: Современная логика и представление знаний",
    page_icon="📚",
    layout="wide",
)

st.title("📚 RAG-система: Современная логика и представление знаний")
st.caption("Embedding-модель: **Quakeer444/Kasya-embed-150M** (RuModernBERT-base, 768 dim, max 2048 tokens) · FAISS + BM25 + Hybrid Search")


@st.cache_resource(show_spinner="Загрузка Kasya-embed-150M и инициализация конвейера...")
def get_pipeline() -> RAGPipeline:
    pipe = RAGPipeline(config_path="config.yaml", project_root=PROJECT_ROOT)
    pipe.build_index(force_rebuild=False)
    return pipe


with st.sidebar:
    st.header("Управление базой знаний")
    uploaded_files = st.file_uploader(
        "Загрузить документы (PDF, TXT, MD)",
        type=["pdf", "txt", "md", "markdown"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        for uf in uploaded_files:
            dest = RAW_DIR / uf.name
            dest.write_bytes(uf.getbuffer())
        st.success(f"Сохранено файлов: {len(uploaded_files)}")

    method = st.selectbox(
        "Метод поиска",
        options=["hybrid", "dense", "bm25"],
        format_func=lambda m: {
            "hybrid": "Hybrid Search (Dense + BM25, RRF + Rerank)",
            "dense": "Dense Retrieval (Kasya-embed-150M + FAISS)",
            "bm25": "BM25 (лексический поиск)",
        }[m],
    )
    top_k = st.slider("Top-K фрагментов", min_value=1, max_value=10, value=5)
    sim_thr = st.slider("Порог cosine similarity", min_value=0.10, max_value=0.90, value=0.45, step=0.01)

    rebuild = st.button("Перестроить индекс", use_container_width=True)

pipe = get_pipeline()
pipe.guard.similarity_threshold = sim_thr

if rebuild:
    with st.spinner("Построение индекса FAISS + BM25..."):
        info = pipe.build_index(force_rebuild=True)
    st.sidebar.success(f"Индекс обновлён: {info.get('num_chunks')} чанков")

col_left, col_right = st.columns([3, 2])

with col_left:
    query = st.text_input(
        "Введите вопрос по дисциплине «Современная логика и представление знаний»:",
        placeholder="Например: В чём отличие дескрипционной логики от логики предикатов первого порядка?",
    )
    ask_btn = st.button("Найти ответ", type="primary")

    if ask_btn and query.strip():
        with st.spinner("Поиск и проверка доказательств..."):
            resp = pipe.answer(query.strip(), method=method, top_k=top_k)

        if resp.abstained:
            st.warning(f"### Ответ: **{resp.answer}**\n\nПричина отказа: {resp.guard.reason}")
        else:
            st.success("### Ответ по базе знаний")
            st.write(resp.answer)

        st.divider()
        st.subheader("Диагностика защиты от галлюцинаций")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top-1 Cosine", f"{resp.guard.top_similarity:.3f}")
        m2.metric("Mean Cosine", f"{resp.guard.mean_top_similarity:.3f}")
        m3.metric("Lexical Overlap", f"{resp.guard.lexical_overlap:.3f}")
        m4.metric("Latency", f"{resp.latency_ms:.1f} ms")
        st.json(resp.guard.checks)

with col_right:
    st.subheader("Найденные источники")
    if ask_btn and query.strip():
        for src in resp.sources:
            with st.expander(
                f"#{src['rank']} {src['source']} (стр. {src['page']}) — dense={src['dense_score']:.3f} | bm25={src['bm25_score']:.2f}"
            ):
                st.write(src["snippet"])
    else:
        docs = sorted(p.name for p in RAW_DIR.glob("*") if p.is_file())
        st.info(f"Документов в базе знаний: {len(docs)}")
        for d in docs:
            st.markdown(f"- `{d}`")

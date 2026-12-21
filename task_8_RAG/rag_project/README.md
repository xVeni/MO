# RAG-система: «Современная логика и представление знаний»

Полноценный локальный Python-проект Retrieval-Augmented Generation (RAG), разработанный для дисциплины **«Современная логика и представление знаний»** с учётом ограничений видеопамяти **NVIDIA GeForce RTX 4060 (8 GB VRAM)**.

- **Основная embedding-модель (единственная для собственных экспериментов):** [`Quakeer444/Kasya-embed-150M`](https://huggingface.co/Quakeer444/Kasya-embed-150M) (`deepvk/RuModernBERT-base`, 149M параметров, 768 dim, max 2048 токенов, Apache-2.0).
- **Поиск:** Dense Retrieval (`FAISS IndexFlatIP`), лексический поиск `BM25Okapi`, Hybrid Search (`RRF` и линейное слияние) + лёгкий лексико-семантический реранкер без загрузки второй крупной модели в VRAM.
- **Защита от галлюцинаций и отказ от ответа:** 5-уровневая проверка достаточности контекста (`HallucinationGuard`) с подбором порога на отдельной валидационной выборке и строгим возвратом `«Не знаю»` при отсутствии доказательств.
- **Поддерживаемые форматы документов:** PDF (с извлечением номеров страниц через PyMuPDF), TXT, Markdown.
- **Интерфейс:** веб-приложение на Streamlit (`app.py`).

---

## 1. Требования к оборудованию

- GPU: NVIDIA GeForce RTX 4060 (8 GB VRAM) или аналогичная с поддержкой CUDA (имеется автоматический CPU fallback).
- RAM: 16 GB рекомендуется.
- Свободное место на диске: ~6–8 GB (виртуальное окружение с PyTorch CUDA, модель `Kasya-embed-150M`, индексы и результаты).
- ОС: Windows 10/11 или Linux.

## 2. Структура проекта

```text
rag_project/
├── data/
│   ├── raw/                     # Исходные документы базы знаний (MD, TXT, PDF)
│   └── processed/               # Валидационный и тестовый наборы вопросов (без утечки)
├── models/
│   └── kasya-embed-150m/        # Автоматически скачанная модель Quakeer444/Kasya-embed-150M
├── indexes/
│   └── default_faiss/           # Сохранённый индекс FAISS + метаданные чанков
├── src/
│   ├── document_loader.py       # Загрузка и очистка PDF, TXT, Markdown
│   ├── text_splitter.py         # Разбиение на перекрывающиеся чанки
│   ├── embeddings.py            # Обёртка Kasya-embed-150M (FP16/BF16, OOM backoff, CPU fallback)
│   ├── vector_store.py          # FAISS с сохранением и загрузкой с диска
│   ├── retrieval.py             # Dense, BM25, Hybrid Search (RRF и linear)
│   ├── reranking.py             # Лёгкий реранкер (без второй нейросети)
│   ├── generation.py            # Генерация ответов (extractive / 4-bit HF / llama.cpp)
│   ├── hallucination_guard.py   # 5-уровневая защита от галлюцинаций («Не знаю»)
│   ├── evaluation.py            # Метрики Retrieval и Abstention
│   └── pipeline.py              # Единый конвейер RAGPipeline
├── experiments/
│   ├── embedding_test.py        # Скачивание и проверка Kasya-embed-150M
│   ├── retrieval_comparison.py  # Сравнение Dense, BM25 и Hybrid Search
│   ├── threshold_experiment.py  # Подбор порога на VAL и проверка на TEST
│   └── chunk_experiment.py      # Исследование chunk_size, overlap и Top-K
├── scripts/
│   ├── create_sample_pdf.py     # Генерация многостраничного русского PDF-конспекта
│   └── generate_figures.py      # Построение графиков по реальным JSON-результатам
├── tests/
│   ├── test_rag.py
│   ├── test_unknown_questions.py
│   └── test_hallucinations.py
├── reports/
│   ├── figures/                 # Графики PNG
│   └── results/                 # Результаты экспериментов JSON
├── app.py                       # Streamlit-интерфейс
├── config.yaml                  # Конфигурация системы
├── requirements.txt             # Зависимости Python
├── README.md
└── REPORT.md                    # Подробный научно-технический отчёт
```

## 3. Установка и настройка окружения (Windows PowerShell)

```powershell
cd rag_project

# 1. Создание виртуального окружения
python -m venv .venv

# 2. Обновление pip
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# 3. Установка PyTorch с поддержкой CUDA 12.8
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128

# 4. Установка остальных зависимостей
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 4. Проверка GPU (RTX 4060) и CUDA

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## 5. Автоматическое скачивание и проверка Kasya-embed-150M

Модель скачивается автоматически через `huggingface_hub.snapshot_download` при первом запуске и кэшируется в `models/kasya-embed-150m/` (повторный запуск не скачивает файлы заново).

```powershell
.\.venv\Scripts\python.exe experiments\embedding_test.py
```

## 6. Генерация PDF-конспекта и построение индекса

```powershell
# Создание демонстрационного 3-страничного русского PDF (если нужно пересоздать)
.\.venv\Scripts\python.exe scripts\create_sample_pdf.py
```

Индекс FAISS сохраняется в `indexes/default_faiss/` и загружается с диска при последующих запусках без пересчёта эмбеддингов.

## 7. Запуск экспериментов и генерация графиков

```powershell
.\.venv\Scripts\python.exe experiments\retrieval_comparison.py
.\.venv\Scripts\python.exe experiments\threshold_experiment.py
.\.venv\Scripts\python.exe experiments\chunk_experiment.py
.\.venv\Scripts\python.exe scripts\generate_figures.py
```

Все числовые результаты сохраняются в `reports/results/*.json`, а графики — в `reports/figures/*.png`.

## 8. Запуск автоматических тестов

```powershell
.\.venv\Scripts\python.exe -m pytest -v tests
```

## 9. Запуск веб-интерфейса Streamlit

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

В интерфейсе доступны: загрузка документов (PDF, TXT, MD), перестроение индекса, выбор метода поиска (`Hybrid`, `Dense`, `BM25`), настройка `Top-K` и порога `cosine similarity`, просмотр источников со страницами и диагностика отказа от ответа (`«Не знаю»`).

## 10. Подробный отчёт

Полный научно-технический отчёт с теорией, сравнением embedding-моделей по опубликованным бенчмаркам, результатами собственных экспериментов, анализом галлюцинаций и обзором русскоязычной научной литературы по поиску интересных моментов в длинных видео находится в файле [`REPORT.md`](REPORT.md).

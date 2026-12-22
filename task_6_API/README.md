Создание виртуального окружения
python -m venv .venv

Активация окружения (Windows)
.venv\Scripts\activate

Установка зависимостей
pip install -r requirements.txt

# Запуск сервера

python -m app.server

# Запуск клиента

python client.py

# Проверка эндпоинтов (PowerShell)

curl http://127.0.0.1:8000/api/v1/ping
curl http://127.0.0.1:8000/api/v1/model_info
curl "http://127.0.0.1:8000/api/v1/prediction?bedrooms=2&view=0&grade=7&sqft_above=1200"
curl -X POST http://127.0.0.1:8000/api/v1/prediction -H "Content-Type: application/json" -d "{\"bedrooms\":2,\"view\":0,\"grade\":7,\"sqft_above\":1200}"

Примеры значений для ручного ввода:

1. bedrooms=2, view=0, grade=7, sqft_above=1200, price_ln=13.383187995686226
2. bedrooms=2, view=0, grade=6, sqft_above=760, price_ln=12.611537753638338
3. bedrooms=3, view=0, grade=8, sqft_above=1700, price_ln=13.592367006650065
4. bedrooms=5, view=2, grade=8, sqft_above=1720, price_ln=13.224919965729422
5. bedrooms=2, view=0, grade=6, sqft_above=720, price_ln=12.71589776896258

task_API/
│
├── app/ # Исходный код API
│ ├── server.py # Сервер FastAPI и маршруты
│ └── ml_tools.py # Загрузка модели и предсказание
│
├── models/ # Модель и метаданные
│ ├── LinReg_house_price_4.pkl # Обученная модель
│ └── model_info.json # Коэффициенты, intercept и R2
│
├── tests/ # Тестирование
│ └── test_model.py # Автотесты API через pytest
│
├── .venv/ # Виртуальное окружение
│
├── .env # Настройки хоста, порта и путей
├── client.py # Консольный клиент
├── requests_examples.md # Примеры HTTP-запросов
├── requirements.txt # Зависимости проекта
└── README.md # Описание проекта

.py — исходный код на Python: сервер, работа с моделью, клиент и тесты.
.pkl — сохранённая обученная модель машинного обучения.
.json — файл с коэффициентами, свободным членом и метрикой R2.
.env — переменные окружения (хост, порт, версия API, пути к файлам).
.md — документация и примеры запросов.
.txt — список зависимостей проекта (requirements.txt).

server.py — поднимает FastAPI, читает .env, грузит модель при старте и отдаёт эндпоинты
ml_tools.py — загружает модель и метаданные, считает предсказание price_ln
client.py — отправляет запрос на работающий сервер и выводит ответ
test_model.py — проверяет эндпоинты и загрузку модели через TestClient

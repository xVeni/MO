from fastapi import FastAPI

# Инициализируем приложение FastAPI
app = FastAPI()

# Создаем эндпоинт GET /ping
@app.get("/ping")
def ping():
    return {"status": "ok"}

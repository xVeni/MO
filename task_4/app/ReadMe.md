Для включения окружения:
.\.venv\Scripts\Activate.ps1

и из него запустить сервер:

Команда для запуска сервера:
uvicorn app.main:app --reload

Теперь есть два варианта:

Первый: открыть ui fastapi : "http://127.0.0.1:8000/docs"
![alt text](image-1.png)

Открыть get запрос и нажать кнопку "try it out"
![alt text](image.png)

и тогда нам вернётся: "status: ok

Второй: напрямую выполнить "http://127.0.0.1:8000/ping"

и тогда нам вернётся: "status: ok

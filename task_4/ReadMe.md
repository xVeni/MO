Шпаргалка по виртуальному окружению “.venv”
Создание “.venv”: python -m venv .venv

![alt text](images/image.png)

После создания окружение нужно включить (активировать):
.venv\Scripts\activate.bat
![alt text](images/image1.png)

Если PowerShell или терминал то:
.\.venv\Scripts\Activate.ps1
![alt text](images/image2.png)

Чтобы установить зависимости:
.\.venv\Scripts\python.exe -m pip install -r requirements_ML.txt -r requirements_service.txt -r requirements_jupyter.txt
![alt text](image3.png)
![alt text](image4.png)

Если мы не уверенны в установке библиотек можем ввести команду "pip list", он вернёт нам список библиотек из виртуального окружения

Чтобы не включать большие не нужные файлы нужно создать gitignore который должен включать в себя:
" # Виртуальное окружение
.venv/
venv/
env/
ENV/

# Кэш Python

\*_/**pycache**/
_.py[cod]
\*$py.class

# переменные окружения

.env "

---

шпаргалка про uv:
Чтобы его установить: python -m pip install uv![alt text](uv/image.png)

Создать окружение:
uv venv

Создать с конкретной версией Python:
uv venv --python 3.12

Активировать в PowerShell или терминале:
.venv\Scripts\activate

Установить зависимости:
uv pip install -r requirements.txt

Установить несколько requirements:
uv pip install -r requirements_ML.txt -r requirements_service.txt -r requirements_jupyter.txt

Установить библиотеку:
uv pip install fastapi uvicorn

Посмотреть установленные библиотеки:
uv pip list

Посмотреть информацию о библиотеке:
uv pip show fastapi

Запустить Python:
uv run python

Запустить FastAPI:
uv run uvicorn app.main:app --reload

Выйти из окружения:
deactivate

---

Создать проект:
uv init

Создать .venv:
uv venv

Добавить библиотеку:
uv add fastapi

Добавить несколько:
uv add fastapi uvicorn requests

Удалить библиотеку:
uv remove requests

Установить зависимости проекта:
uv sync

Посмотреть зависимости:
uv tree

Запустить Python:
uv run python main.py

Запустить FastAPI:
uv run uvicorn app.main:app --reload

Обновить зависимости:
uv lock --upgrade

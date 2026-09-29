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

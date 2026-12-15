# Веб-приложение на Gradio — прогноз стоимости жилья (`price_ln`)

Веб-интерфейс на `gradio` для предсказания `price_ln` с помощью заранее обученной модели линейной регрессии (`LinReg.pkl`).

## Форматы файлов

- `models/LinReg.pkl` — сериализованная через `pickle` модель `scikit-learn` (`LinearRegression`), обученная на 13 признаках.
- `app/model_utils.py` — загрузка модели при старте, расчёт предсказания, уравнение в LaTeX и построение графиков рассеяния.
- `app/app.py` — веб-форма на `gradio` с полями ввода и кнопками готовых сценариев.
- `requirements.txt` — список зависимостей проекта.

python -m venv venv

# Windows (PowerShell):

venv\Scripts\Activate.ps1

# Linux / macOS:

source venv/bin/activateв

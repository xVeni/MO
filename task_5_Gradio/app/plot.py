import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from model import model

DATA_PATH = Path(__file__).parent.parent / "models" / "subsample_18(2).csv"
data = pd.read_csv(DATA_PATH)


def create_scatter_plot(bedrooms: int, view: int, grade: int, sqft_above: float, predicted_price_ln: float) -> plt.Figure:
    """
    Построение диаграммы рассеяния и линии предсказаний модели.

    :param bedrooms: количество спален
    :param view: оценка вида из дома
    :param grade: оценка качества постройки
    :param sqft_above: площадь дома над уровнем земли
    :param predicted_price_ln: предсказанное значение price_ln
    :return: объект графика matplotlib
    """

    fig, ax = plt.subplots(figsize=(8, 5))

    # Точки обучающей выборки
    ax.scatter(
        data["sqft_above"],
        data["price_ln"],
        label="Обучающая выборка",
        color="blue",
        alpha=0.5
    )

    # Строим диапазон значений площади
    x_line = np.linspace(
        data["sqft_above"].min(),
        data["sqft_above"].max(),
        100
    )

    # Формируем данные для предсказания модели
    line_data = pd.DataFrame({
        "bedrooms": bedrooms,
        "view": view,
        "grade": grade,
        "sqft_above": x_line
    })

    # Получаем предсказания модели
    y_line = model.predict(line_data)

    # Линия регрессии модели
    ax.plot(
        x_line,
        y_line,
        color="green",
        linewidth=2,
        label="Линия регрессии модели"
    )

    # Точка пользователя
    ax.scatter(
        sqft_above,
        predicted_price_ln,
        label="Ваш дом (прогноз)",
        color="red",
        s=120,
        edgecolors="black",
        zorder=5
    )

    ax.set_xlabel("Площадь дома (sqft_above)")
    ax.set_ylabel("Логарифм цены (price_ln)")
    ax.set_title("Зависимость Логарифма цены (price_ln) от площади дома (sqft_above)")

    ax.legend()
    ax.grid(True, alpha=0.3)

    return fig
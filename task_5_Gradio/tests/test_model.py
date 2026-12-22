import sys
from pathlib import Path

import numpy as np

APP_PATH = Path(__file__).parent.parent / "app"
sys.path.insert(0, str(APP_PATH))

from model import predict_price


def test_predict_price() -> None:
    """
    Проверка предсказания модели для первого дома.

    :return: ничего не возвращает
    """

    # Первый дом
    bedrooms = 2
    view = 1
    grade = 7
    sqft_above = 1200

    prediction = predict_price(
        bedrooms,
        view,
        grade,
        sqft_above
    )

    expected = (
        10.917615637758782
        + 0.041278 * bedrooms
        + 0.141332 * view
        + 0.237345 * grade
        + 0.000075 * sqft_above
    )

    assert np.isclose(prediction, expected, atol=0.001), (
        f"Ошибка для первого дома: ожидалось {expected}, получено {prediction}"
    )


def test_predict_price_second() -> None:
    """
    Проверка предсказания модели для второго дома.

    :return: ничего не возвращает
    """

    # Второй дом
    bedrooms = 3
    view = 2
    grade = 8
    sqft_above = 1500

    prediction = predict_price(
        bedrooms,
        view,
        grade,
        sqft_above
    )

    expected = (
        10.917615637758782
        + 0.041278 * bedrooms
        + 0.141332 * view
        + 0.237345 * grade
        + 0.000075 * sqft_above
    )

    assert np.isclose(prediction, expected, atol=0.001), (
        f"Ошибка для второго дома: ожидалось {expected}, получено {prediction}"
    )


if __name__ == "__main__":
    test_predict_price()
    print("Первый дом тест пройден")

    test_predict_price_second()
    print("Второй дом тест пройден")


import json
import pickle
from typing import Any, Dict, Optional

import pandas as pd

model: Optional[Any] = None
model_info: Optional[Dict[str, Any]] = None


def load_model(model_path: str) -> Any:
    """
    Загружает обученную модель из .pkl файла в глобальную переменную model.

    :param model_path: путь к файлу модели (например, models/LinReg_house_price_4.pkl)
    :return: загруженный объект модели
    """
    global model
    with open(model_path, "rb") as file:
        model = pickle.load(file)
    return model


def load_model_info(info_path: str) -> Dict[str, Any]:
    """
    Загружает параметры и метрики модели из JSON в глобальную переменную model_info.

    :param info_path: путь к файлу model_info.json
    :return: словарь с коэффициентами, intercept и R2
    """
    global model_info
    with open(info_path, "r", encoding="utf-8") as file:
        model_info = json.load(file)
    return model_info


def predict_price(
    bedrooms: int,
    view: int,
    grade: int,
    sqft_above: float,
) -> float:
    """
    Предсказывает логарифм стоимости дома (price_ln) по 4 признакам.

    :param bedrooms: количество спален
    :param view: оценка вида из дома
    :param grade: оценка качества постройки
    :param sqft_above: площадь дома над уровнем земли
    :return: предсказанное значение price_ln
    """
    global model

    if model is None:
        raise RuntimeError("Модель не загружена. Сначала вызовите load_model().")

    features_df: pd.DataFrame = pd.DataFrame(
        [
            {
                "bedrooms": bedrooms,
                "view": view,
                "grade": grade,
                "sqft_above": sqft_above,
            }
        ]
    )

    prediction = model.predict(features_df)
    return float(prediction[0])


def get_model_info() -> Dict[str, Any]:
    """
    Возвращает загруженные метаданные модели (коэффициенты, intercept и R2).

    :return: словарь с параметрами и метриками модели
    """
    global model_info

    if model_info is None:
        raise RuntimeError(
            "Информация о модели не загружена. Сначала вызовите load_model_info()."
        )

    return model_info
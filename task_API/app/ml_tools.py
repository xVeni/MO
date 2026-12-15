import json
import os
import pickle
from dotenv import load_dotenv
import numpy as np
import pandas as pd

# Загружаем переменные из файла .env
load_dotenv()

# Список 13 признаков в том же порядке, как при обучении модели
FEATURES: list[str] = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "view",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
]

MODEL_PATH: str = os.getenv(
    "MODEL_PATH", "models/LinReg.pkl"
)  # путь к модели (str)
R2_SCORE: float = float(
    os.getenv("R2_SCORE", "0.7445")
)  # заранее посчитанный R2 (float)

# Загружаем модель в память один раз при старте сервера
with open(MODEL_PATH, "rb") as f:
  model = pickle.load(f)  # обученная модель LinearRegression


def predict_target(values: list[float]) -> float:
  """Делает предсказание price_ln по списку из 13 признаков.

    Аргументы:
    - values (list[float]): список значений всех 13 признаков в порядке FEATURES.

    Возвращает:
    - float: предсказанное значение целевой переменной price_ln.
    """
  df_input: pd.DataFrame = pd.DataFrame(
      [values], columns=FEATURES
  )  # таблица из 1 строки
  pred: float = float(model.predict(df_input)[0])  # предсказание модели
  return pred


def get_model_info() -> dict:
  """Возвращает коэффициенты линейной регрессии, свободный член и метрику R2.

    Возвращает:
    - dict: словарь с названием модели, R2, intercept и коэффициентами по признакам.
    """
  coefs_arr: np.ndarray = model.coef_  # массив весов признаков
  intercept_val: float = float(model.intercept_)  # свободный член

  # Собираем словарь {название_признака: коэффициент}
  coefs_dict: dict[str, float] = {
      name: round(float(w), 4) for name, w in zip(FEATURES, coefs_arr)
  }

  info: dict = {
      "model_type": type(model).__name__,
      "target": "price_ln",
      "r2": R2_SCORE,
      "intercept": round(intercept_val, 4),
      "coefficients": coefs_dict,
  }
  return info
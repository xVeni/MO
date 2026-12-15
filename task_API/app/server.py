import os
from dotenv import load_dotenv
from app.ml_tools import FEATURES, get_model_info, predict_target
from fastapi import FastAPI
from pydantic import BaseModel, Field
import uvicorn

# Загружаем настройки из .env
load_dotenv()

HOST: str = os.getenv("HOST", "127.0.0.1")  # адрес сервера (str)
PORT: int = int(os.getenv("PORT", "8000"))  # порт сервера (int)

app: FastAPI = FastAPI(
    title="House Prices Linear Regression API",
    description="Простой API-сервер на FastAPI для предсказания price_ln",
    version="1.0.0",
)


class HouseFeatures(BaseModel):
  """Схема входных данных (13 признаков дома) для POST-запроса."""

  bedrooms: float = Field(..., examples=[3.0])
  bathrooms: float = Field(..., examples=[1.75])
  sqft_living: float = Field(..., examples=[1310.0])
  sqft_lot: float = Field(..., examples=[8600.0])
  floors: float = Field(..., examples=[1.0])
  view: float = Field(..., examples=[0.0])
  grade: float = Field(..., examples=[7.0])
  sqft_above: float = Field(..., examples=[1310.0])
  sqft_basement: float = Field(..., examples=[0.0])
  yr_built: float = Field(..., examples=[1987.0])
  yr_renovated: float = Field(..., examples=[0.0])
  lat: float = Field(..., examples=[47.6860])
  long: float = Field(..., examples=[-122.185])

  def to_list(self) -> list[float]:
    """Преобразует поля модели Pydantic в упорядоченный список признаков.

        Возвращает:
        - list[float]: список из 13 чисел в порядке FEATURES.
        """
    vals: list[float] = [getattr(self, name) for name in FEATURES]
    return vals


@app.get("/api/v1/ping")
def ping() -> dict[str, str]:
  """Проверка работоспособности сервера.

    Возвращает:
    - dict[str, str]: статус ответа сервера.
    """
  status_msg: dict[str, str] = {"status": "ok"}
  return status_msg


@app.get("/api/v1/model_info")
def model_info() -> dict:
  """Возвращает коэффициенты модели и метрику R2.

    Возвращает:
    - dict: информация о модели и её параметрах.
    """
  info: dict = get_model_info()
  return info


@app.post("/api/v1/prediction")
def predict(features: HouseFeatures) -> dict[str, float]:
  """Принимает признаки в JSON и возвращает предсказанное значение price_ln.

    Аргументы:
    - features (HouseFeatures): JSON с 13 признаками дома.

    Возвращает:
    - dict[str, float]: предсказанное значение целевой переменной.
    """
  values: list[float] = features.to_list()  # список признаков
  pred: float = predict_target(values)  # предсказание модели
  result: dict[str, float] = {"prediction": round(pred, 4)}
  return result


if __name__ == "__main__":
  uvicorn.run("app.server:app", host=HOST, port=PORT, reload=True)
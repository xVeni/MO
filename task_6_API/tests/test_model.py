import os
from typing import Any, Dict

from dotenv import load_dotenv
from fastapi.testclient import TestClient

from app.server import app

# Загружаем параметры из .env для формирования префикса версии
load_dotenv()
API_VERSION: str = os.environ["API_VERSION"]
PREFIX: str = f"/api/{API_VERSION}"


def test_ping() -> None:
  """
  Проверяет базовую доступность эндпоинта /ping.
  """
  with TestClient(app) as client:
    response = client.get(f"{PREFIX}/ping")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info() -> None:
  """
  Проверяет, что /model_info возвращает коэффициенты и метрику R2.
  """
  with TestClient(app) as client:
    response = client.get(f"{PREFIX}/model_info")
    assert response.status_code == 200
    data: Dict[str, Any] = response.json()
    assert "coefficients" in data
    assert "r2_cv5_mean" in data


def test_prediction_post() -> None:
  """
  Проверяет POST-предсказание по 4 признакам дома.
  """
  payload: Dict[str, Any] = {
    "bedrooms": 3,
    "view": 1,
    "grade": 7,
    "sqft_above": 1800.0,
  }
  with TestClient(app) as client:
    response = client.post(f"{PREFIX}/prediction", json=payload)
    assert response.status_code == 200
    data: Dict[str, Any] = response.json()
    assert isinstance(data["price_ln"], float)


def test_prediction_get() -> None:
  """
  Проверяет GET-предсказание по query-параметрам.
  """
  params: Dict[str, Any] = {
    "bedrooms": 3,
    "view": 1,
    "grade": 7,
    "sqft_above": 1800.0,
  }
  with TestClient(app) as client:
    response = client.get(f"{PREFIX}/prediction", params=params)
    assert response.status_code == 200
    data: Dict[str, Any] = response.json()
    assert isinstance(data["price_ln"], float)
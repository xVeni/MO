import os
from dotenv import load_dotenv
import requests

load_dotenv()

BASE_URL: str = (
    f"http://{os.getenv('HOST', '127.0.0.1')}:{os.getenv('PORT', '8000')}/api/v1"
)


def main() -> None:
  """Выполняет несколько запросов к API-серверу и выводит результаты в консоль."""
  # 1. Проверка /ping
  ping_resp = requests.get(f"{BASE_URL}/ping", timeout=5)
  print("GET /ping:", ping_resp.status_code, ping_resp.json())

  # 2. Получение коэффициентов и R2 (/model_info)
  info_resp = requests.get(f"{BASE_URL}/model_info", timeout=5)
  info_data: dict = info_resp.json()
  print("GET /model_info -> R2:", info_data.get("r2"))
  print("Коэффициенты:", info_data.get("coefficients"))

  # 3. Несколько тестовых запросов на предсказание (/prediction)
  test_houses: list[dict[str, float]] = [
      {
          "bedrooms": 2.0,
          "bathrooms": 1.0,
          "sqft_living": 600.0,
          "sqft_lot": 4000.0,
          "floors": 1.0,
          "view": 0.0,
          "grade": 5.0,
          "sqft_above": 600.0,
          "sqft_basement": 0.0,
          "yr_built": 1933.0,
          "yr_renovated": 0.0,
          "lat": 47.5065,
          "long": -122.339,
      },
      {
          "bedrooms": 3.0,
          "bathrooms": 1.75,
          "sqft_living": 1310.0,
          "sqft_lot": 8600.0,
          "floors": 1.0,
          "view": 0.0,
          "grade": 7.0,
          "sqft_above": 1310.0,
          "sqft_basement": 0.0,
          "yr_built": 1987.0,
          "yr_renovated": 0.0,
          "lat": 47.6860,
          "long": -122.185,
      },
  ]

  for idx, house in enumerate(test_houses, start=1):
    pred_resp = requests.post(f"{BASE_URL}/prediction", json=house, timeout=5)
    print(f"Запрос #{idx} -> POST /prediction:", pred_resp.json())


if __name__ == "__main__":
  main()
import os

import requests
from dotenv import load_dotenv

load_dotenv()

BASE_URL: str = (
    f"http://{os.environ['API_HOST']}:{os.environ['API_PORT']}/api/{os.environ['API_VERSION']}"
)


def main() -> None:
    """
    Отправляет POST-запрос с признаками дома на /prediction и печатает ответ.
    """
    payload: dict = {
        "bedrooms": 3,
        "view": 1,
        "grade": 7,
        "sqft_above": 1800.0,
    }
    resp: requests.Response = requests.post(
        f"{BASE_URL}/prediction",
        json=payload,
        timeout=5,
    )
    print(resp.status_code, resp.json())


if __name__ == "__main__":
    main()
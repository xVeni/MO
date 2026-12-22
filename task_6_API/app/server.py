import os
from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI
from pathlib import Path


from app.ml_tools import get_model_info, load_model, load_model_info, predict_price

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Чтение переменных из .env
load_dotenv()

API_HOST: str = os.environ["API_HOST"]
API_PORT: int = int(os.environ["API_PORT"])
API_VERSION: str = os.environ["API_VERSION"]
MODEL_PATH: str = os.environ["MODEL_PATH"]
MODEL_INFO_PATH: str = os.environ["MODEL_INFO_PATH"]

app: FastAPI = FastAPI(title="House Price API", version=API_VERSION)
router: APIRouter = APIRouter(prefix=f"/api/{API_VERSION}")


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(app: FastAPI):
  """
  Выполняет действия при запуске и остановке сервера FastAPI.

  :param app: экземпляр приложения FastAPI
  """
  load_model(MODEL_PATH)
  load_model_info(MODEL_INFO_PATH)
  yield

app = FastAPI(title="House Price API", version=API_VERSION, lifespan=lifespan)


from pydantic import BaseModel
class PredictionRequest(BaseModel):
  """
  Входные признаки дома для POST-запроса к модели.

  :param bedrooms: количество спален
  :param view: оценка вида из дома
  :param grade: оценка качества постройки
  :param sqft_above: площадь дома над уровнем земли
  """

  bedrooms: int
  view: int
  grade: int
  sqft_above: float


class PredictionResponse(BaseModel):
  """
  Ответ модели с предсказанным логарифмом цены.

  :param price_ln: предсказанное значение целевого признака price_ln
  """

  price_ln: float



from typing import Any, Dict
from fastapi import HTTPException


@router.get("/ping")
def ping() -> Dict[str, str]:
    """
    Проверяет, что сервер запущен и отвечает.

    :return: словарь со статусом ok
    """
    return {"status": "ok"}


@router.get("/model_info")
def model_info() -> Dict[str, Any]:
    """
    Возвращает коэффициенты модели линейной регрессии и метрику R2.

    :return: словарь с параметрами модели из model_info.json
    """
    try:
        return get_model_info()
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/prediction", response_model=PredictionResponse)
def prediction_post(payload: PredictionRequest) -> PredictionResponse:
    """
    Принимает признаки в JSON (POST) и возвращает предсказание price_ln.

    :param payload: входные признаки дома
    :return: предсказанное значение price_ln
    """
    try:
        value: float = predict_price(
            bedrooms=payload.bedrooms,
            view=payload.view,
            grade=payload.grade,
            sqft_above=payload.sqft_above,
        )
        return PredictionResponse(price_ln=value)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/prediction", response_model=PredictionResponse)
def prediction_get(bedrooms: int, view: int, grade: int, sqft_above: float) -> PredictionResponse:
  """
  Принимает признаки в query-параметрах (GET) и возвращает предсказание price_ln.

  :param bedrooms: количество спален
  :param view: оценка вида из дома
  :param grade: оценка качества постройки
  :param sqft_above: площадь дома над уровнем земли
  :return: предсказанное значение price_ln
  """
  try:
    value: float = predict_price(
      bedrooms=bedrooms,
      view=view,
      grade=grade,
      sqft_above=sqft_above,
    )
    return PredictionResponse(price_ln=value)
  except RuntimeError as exc:
    raise HTTPException(status_code=500, detail=str(exc))

app.include_router(router)

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host=API_HOST, port=API_PORT, reload=True)
import asyncio
import pickle
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import cast

import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field
from sklearn.pipeline import Pipeline

from mlops_from_data_to_api.model import FEATURES


class Listing(BaseModel):
    """Характеристики объявления для оценки стоимости аренды."""

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        str_strip_whitespace=True,
        str_min_length=1,
    )

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    accommodates: int = Field(ge=1)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, ge=1)
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


class Prediction(BaseModel):
    """Прогноз стоимости аренды."""

    prediction: float


def load_model() -> Pipeline:
    """Прочитать обученный пайплайн из файла модели."""
    with Path("artifacts/model.pkl").open("rb") as stream:
        model = pickle.load(stream)
    if not isinstance(model, Pipeline):
        raise TypeError("В model.pkl ожидался sklearn Pipeline")
    return model


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Загрузить пайплайн до начала обработки запросов."""
    app.state.model = await asyncio.to_thread(load_model)
    yield


app = FastAPI(title="Оценка стоимости аренды в Лондоне", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing, request: Request) -> Prediction:
    """Вернуть прогноз по характеристикам одного объявления."""
    model = cast(Pipeline, request.app.state.model)
    features = pd.DataFrame([listing.model_dump()], columns=FEATURES)
    return Prediction(prediction=float(model.predict(features)[0]))

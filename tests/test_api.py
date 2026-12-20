import pandas as pd
import pytest
from fastapi.testclient import TestClient
from httpx2 import Response
from pytest_bdd import given, scenario, then, when
from sklearn.pipeline import Pipeline

from mlops_from_data_to_api import api
from mlops_from_data_to_api.model import FEATURES


@scenario("features/predict.feature", "Прогноз по одному объявлению")
def test_predict() -> None:
    pass


@given("API использует обученную модель")
def provide_model(pipeline: Pipeline, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "load_model", lambda: pipeline)


@when("отправляем объявление в POST /predict", target_fixture="response")
def request_prediction(listings: pd.DataFrame) -> Response:
    with TestClient(api.app) as client:
        return client.post("/predict", json=listings[FEATURES].iloc[0].to_dict())


@then("API возвращает прогноз модели")
def check_prediction(response: Response, pipeline: Pipeline, listings: pd.DataFrame) -> None:
    assert response.status_code == 200
    expected = pipeline.predict(listings[FEATURES].head(1))[0]
    assert response.json()["prediction"] == pytest.approx(expected)

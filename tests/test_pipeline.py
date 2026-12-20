from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from pytest_bdd import given, scenario, then, when
from sklearn.pipeline import Pipeline

from mlops_from_data_to_api.api import load_model
from mlops_from_data_to_api.model import FEATURES
from mlops_from_data_to_api.train import save_model


@pytest.mark.parametrize("size", [1, 3, 6])
@scenario("features/pipeline.feature", "Обработка пропусков")
def test_pipeline_predictions(size: int) -> None:
    pass


@given("в объявлениях не указано число спален", target_fixture="sample")
def missing_bedrooms(listings: pd.DataFrame, size: int) -> pd.DataFrame:
    sample = listings[FEATURES].head(size).copy()
    sample["bedrooms"] = np.nan
    return sample


@when("пайплайн преобразует признаки", target_fixture="transformed")
def transform_features(pipeline: Pipeline, sample: pd.DataFrame) -> NDArray[np.float64]:
    return pipeline.named_steps["preprocess"].transform(sample)


@then("пропуски заполнены и для каждого объявления есть прогноз")
def check_predictions(
    transformed: NDArray[np.float64], pipeline: Pipeline, sample: pd.DataFrame
) -> None:
    assert np.isfinite(transformed).all()
    predictions = pipeline.predict(sample)
    assert predictions.shape == (len(sample),)
    assert np.isfinite(predictions).all()


@scenario("features/pipeline.feature", "Загрузка сохранённого пайплайна")
def test_pipeline_round_trip() -> None:
    pass


@given("обученный пайплайн сохранён на диск")
def save_pipeline(pipeline: Pipeline, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    save_model(pipeline, Path("artifacts/model.pkl"))


@when("загружаем пайплайн из файла", target_fixture="restored")
def restore_pipeline() -> Pipeline:
    return load_model()


@then("прогнозы совпадают с исходными")
def check_round_trip(pipeline: Pipeline, restored: Pipeline, listings: pd.DataFrame) -> None:
    features = listings[FEATURES]
    np.testing.assert_allclose(restored.predict(features), pipeline.predict(features))

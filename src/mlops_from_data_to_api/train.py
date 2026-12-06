import os
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline

from mlops_from_data_to_api.data import prepare_listings, read_s3_csv
from mlops_from_data_to_api.model import FEATURES, make_preprocessor, make_price_regressor


def save_model(model: Pipeline, path: Path) -> None:
    """Сохранить обученный пайплайн с заменой файла.

    Args:
        model: Обученный пайплайн.
        path: Путь к итоговому файлу.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        with staged.open("wb") as stream:
            pickle.dump(model, stream, protocol=pickle.HIGHEST_PROTOCOL)
        staged.replace(path)


def main() -> None:
    """Обучить модель на истории из S3 и оценить её."""
    raw = read_s3_csv(
        bucket=os.environ["S3_BUCKET"],
        key=os.environ["S3_KEY"],
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
    )
    listings = prepare_listings(raw)
    dates = listings["snapshot_date"]
    if dates.isna().any() or dates.nunique() < 2:
        raise ValueError
    test_date = dates.max()
    history = listings.loc[dates < test_date]
    test = listings.loc[dates == test_date]

    pipeline = Pipeline([("preprocess", make_preprocessor()), ("price", make_price_regressor(42))])
    pipeline.fit(history[FEATURES], history["price"])
    predictions = pipeline.predict(test[FEATURES])
    mae = mean_absolute_error(test["price"], predictions)
    rmse = root_mean_squared_error(test["price"], predictions)
    print(f"Обучение: {len(history)} строк. Тест за {test_date:%Y-%m-%d}: {len(test)} строк.")
    print(f"MAE = {mae:.2f}, RMSE = {rmse:.2f}")

    model_path = Path("artifacts/model.pkl")
    save_model(pipeline, model_path)
    print(f"Модель сохранена в {model_path}")


if __name__ == "__main__":
    main()

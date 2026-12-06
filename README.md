# Оценка стоимости аренды в Лондоне

Нужно предсказать цену `price` по характеристикам жилья. Данные `listings.csv` с объявлениями Inside Airbnb. Одна строка соответствует объявлению на дату выгрузки.

## Структура и запуск

`src/mlops_from_data_to_api/` это основной пакет проекта, а в `.github/workflows/` основные линтинг проверки Ruff и mypy.

```sh
uv sync --locked --group notebook
uv run --no-sync jupyter lab
```

## Данные из S3

Для хранилища в env нужно задать `S3_ENDPOINT_URL=https://storage.yandexcloud.net` `AWS_DEFAULT_REGION=ru-central1`

# Оценка стоимости аренды в Лондоне

Нужно предсказать цену `price` по характеристикам жилья. Данные `listings.csv` с объявлениями Inside Airbnb. Одна строка соответствует объявлению на дату выгрузки.

## Структура и запуск

`src/mlops_from_data_to_api/` это основной пакет проекта, а в `.github/workflows/` основные линтинг проверки Ruff и mypy.

```sh
uv sync --locked --group notebook
uv run --no-sync jupyter lab
```

## Данные из S3

Создайте `.env` по образцу `.env.example` и укажите ключи доступа к S3.

## Пакетное обучение в Docker

```sh
docker compose run --build --rm train
```

## API прогноза

```sh
docker compose up --build
```

Схема API доступна в [ReDoc](http://127.0.0.1:8000/redoc).

Пример тела запроса `POST /predict`

```json
{
  "latitude": 51.5111,
  "longitude": -0.19825,
  "accommodates": 2,
  "bathrooms": 1,
  "bedrooms": 1,
  "beds": 1,
  "minimum_nights": 4,
  "neighbourhood_cleansed": "Kensington and Chelsea",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

Поле `prediction` в ответе содержит прогноз стоимости аренды.

from contextlib import closing

import boto3
import pandas as pd


def read_s3_csv(
    bucket: str,
    key: str,
    *,
    endpoint_url: str | None = None,
) -> pd.DataFrame:
    """Прочитать CSV с объявлениями из S3.

    Args:
        bucket: Имя бакета.
        key: Полный ключ объекта в бакете.
        endpoint_url: Адрес хранилища.

    Returns:
        Таблица объявлений.
    """
    with closing(boto3.client("s3", endpoint_url=endpoint_url)) as client:
        response = client.get_object(Bucket=bucket, Key=key)
        with closing(response["Body"]) as body:
            return pd.read_csv(body, dtype={"listing_id": "string"})


def prepare_listings(raw: pd.DataFrame) -> pd.DataFrame:
    """Подготовить по одной записи на объявление и дату выгрузки.

    Args:
        raw: Исходная таблица объявлений.

    Returns:
        Копия таблицы без точных дублей с датами в формате datetime.

    Raises:
        ValueError: Для объявления на одну дату остались разные записи.
    """
    listings = raw.drop_duplicates().copy()
    listings["snapshot_date"] = pd.to_datetime(listings["snapshot_date"])
    if listings.duplicated(["listing_id", "snapshot_date"]).any():
        raise ValueError("Для объявления на одну дату найдены разные записи")
    return listings

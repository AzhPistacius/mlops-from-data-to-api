from io import BytesIO
from textwrap import dedent
from unittest.mock import patch

import pandas as pd
from pytest_bdd import given, scenario, then, when

from mlops_from_data_to_api.data import prepare_listings, read_s3_csv


@scenario("features/data.feature", "Чтение CSV из S3 и удаление дублей")
def test_read_and_prepare_listings() -> None:
    pass


@given("в CSV есть дубль и две цены одного объявления за разные даты", target_fixture="csv")
def listings_csv() -> bytes:
    csv = """
        listing_id,snapshot_date,price
        001,2026-03-01,100
        001,2026-03-01,100
        001,2026-06-01,120
    """
    return dedent(csv).encode()


@when("читаем CSV из S3 и подготавливаем данные", target_fixture="prepared")
def read_and_prepare(csv: bytes) -> pd.DataFrame:
    with patch("mlops_from_data_to_api.data.boto3.client") as client:
        client.return_value.get_object.return_value = {"Body": BytesIO(csv)}
        raw = read_s3_csv("test-bucket", "listings.csv")
        client.return_value.get_object.assert_called_once_with(
            Bucket="test-bucket", Key="listings.csv"
        )
    return prepare_listings(raw)


@then("для каждой даты остаётся одна запись с исходным идентификатором и ценой")
def check_listings(prepared: pd.DataFrame) -> None:
    assert prepared["listing_id"].tolist() == ["001", "001"]
    assert prepared["snapshot_date"].tolist() == [
        pd.Timestamp("2026-03-01"),
        pd.Timestamp("2026-06-01"),
    ]
    assert prepared["price"].tolist() == [100, 120]

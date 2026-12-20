import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from mlops_from_data_to_api.model import FEATURES, make_preprocessor, make_price_regressor


@pytest.fixture(scope="session")
def listings() -> pd.DataFrame:
    areas = [("Ginza", 35.672, 139.765, 90), ("Shibuya", 35.659, 139.701, 70)]
    return pd.DataFrame(
        {
            "latitude": latitude,
            "longitude": longitude,
            "accommodates": 2 * bedrooms,
            "bathrooms": 1,
            "bedrooms": bedrooms,
            "beds": bedrooms,
            "minimum_nights": 2,
            "neighbourhood_cleansed": area,
            "property_type": "Entire rental unit",
            "room_type": "Entire home/apt",
            "price": base_price + 30 * bedrooms,
        }
        for area, latitude, longitude, base_price in areas
        for bedrooms in (1, 2, 3)
    )


@pytest.fixture(scope="session")
def pipeline(listings: pd.DataFrame) -> Pipeline:
    regressor = make_price_regressor(42).set_params(
        regressor__boosting__iterations=3,
        regressor__boosting__depth=2,
        regressor__forest__n_estimators=3,
        regressor__forest__max_samples=None,
    )
    model = Pipeline([("preprocess", make_preprocessor()), ("price", regressor)])
    model.fit(listings[FEATURES], listings["price"])
    return model

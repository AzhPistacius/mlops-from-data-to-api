import numpy as np
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor, VotingRegressor
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bathrooms",
    "bedrooms",
    "beds",
    "minimum_nights",
]
CATEGORICAL_FEATURES = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def make_preprocessor() -> ColumnTransformer:
    """Создать преобразование признаков."""
    return ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def make_price_regressor(random_seed: int) -> TransformedTargetRegressor:
    """Создать ансамбль для прогноза стоимости аренды.

    Args:
        random_seed: Случайное число.

    Returns:
        Регрессор.
    """
    boosting = CatBoostRegressor(
        iterations=700,
        depth=8,
        learning_rate=0.055,
        l2_leaf_reg=6,
        random_seed=random_seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
    )
    forest = RandomForestRegressor(
        n_estimators=180,
        min_samples_leaf=2,
        max_features=0.8,
        max_samples=0.85,
        n_jobs=4,
        random_state=random_seed,
    )
    ensemble = VotingRegressor([("boosting", boosting), ("forest", forest)], weights=[2, 1])
    return TransformedTargetRegressor(regressor=ensemble, func=np.log1p, inverse_func=np.expm1)

"""Shared fixtures: a small synthetic dataset resembling listings.csv."""

import numpy as np
import pandas as pd
import pytest

NUMERIC = [
    "latitude", "longitude", "accommodates",
    "bathrooms", "bedrooms", "beds", "minimum_nights",
]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]


def make_listings(n_train=60, n_test=20, seed=0) -> pd.DataFrame:
    """Generates a dataset with two snapshots and missing values in features."""
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    accommodates = rng.integers(1, 8, n)
    frame = pd.DataFrame({
        "listing_id": np.arange(1, n + 1),
        "snapshot_date": ["2026-03-21"] * n_train + ["2026-09-17"] * n_test,
        "latitude": rng.normal(51.5, 0.05, n),
        "longitude": rng.normal(-0.1, 0.05, n),
        "accommodates": accommodates,
        "bathrooms": rng.choice([1.0, 1.5, 2.0], n),
        "bedrooms": rng.integers(1, 4, n).astype(float),
        "beds": rng.integers(1, 5, n).astype(float),
        "minimum_nights": rng.integers(1, 5, n).astype(float),
        "neighbourhood_cleansed": rng.choice(["Camden", "Hackney", "Newham"], n),
        "property_type": rng.choice(["Entire rental unit", "Private room in home"], n),
        "room_type": rng.choice(["Entire home/apt", "Private room"], n),
    })
    frame["price"] = 40 + 25 * accommodates + rng.normal(0, 5, n)
    # Missing values to test imputation
    frame.loc[[3, 7, 12], "bedrooms"] = np.nan
    frame.loc[[5, 21], "neighbourhood_cleansed"] = None
    return frame


@pytest.fixture
def listings() -> pd.DataFrame:
    return make_listings()


@pytest.fixture
def features_and_target(listings):
    from ml_project.model import prepare_features

    return prepare_features(listings, "price")


@pytest.fixture
def fitted_pipeline(features_and_target):
    """Pipeline trained on a tiny sample (takes a fraction of a second)."""
    from ml_project.model import build_pipeline

    X, y, numeric, categorical = features_and_target
    pipeline = build_pipeline(numeric, categorical)
    pipeline.set_params(model__n_estimators=10)
    pipeline.fit(X, y)
    return pipeline

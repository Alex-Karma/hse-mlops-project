"""Tests for sklearn Pipeline transformations and predictions."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from ml_project.model import build_pipeline, build_preprocessor


def test_pipeline_structure(fitted_pipeline):
    assert isinstance(fitted_pipeline, Pipeline)
    assert [name for name, _ in fitted_pipeline.steps] == ["preprocessing", "model"]


def test_preprocessor_output_has_no_nans(features_and_target):
    X, _, numeric, categorical = features_and_target
    assert X.isna().any().any(), "the fixture must contain missing values"

    preprocessor = build_preprocessor(numeric, categorical)
    transformed = preprocessor.fit_transform(X)
    dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed

    assert dense.shape[0] == len(X)
    assert not np.isnan(dense).any()


def test_preprocessor_column_count(features_and_target):
    X, _, numeric, categorical = features_and_target
    preprocessor = build_preprocessor(numeric, categorical).fit(X)

    n_onehot = sum(
        X[column].fillna("__MISSING__").nunique() for column in categorical
    )
    assert preprocessor.get_feature_names_out().shape[0] == len(numeric) + n_onehot


def test_numeric_part_is_scaled(features_and_target):
    X, _, numeric, categorical = features_and_target
    preprocessor = build_preprocessor(numeric, categorical).fit(X)

    numeric_part = preprocessor.named_transformers_["numbers"].transform(X[numeric])

    np.testing.assert_allclose(numeric_part.mean(axis=0), 0, atol=0.3)
    np.testing.assert_allclose(numeric_part.std(axis=0), 1, atol=0.1)


def test_imputer_learns_median_from_train_only(features_and_target):
    X, _, numeric, categorical = features_and_target
    preprocessor = build_preprocessor(numeric, categorical).fit(X)
    imputer = preprocessor.named_transformers_["numbers"].named_steps["imputer"]
    bedrooms_idx = numeric.index("bedrooms")

    assert imputer.statistics_[bedrooms_idx] == pytest.approx(X["bedrooms"].median())

    # New data does not change the learned median
    new = X.head(3).copy()
    new["bedrooms"] = 100.0
    preprocessor.transform(new)
    assert imputer.statistics_[bedrooms_idx] == pytest.approx(X["bedrooms"].median())


def test_predict_returns_one_value_per_row(fitted_pipeline, features_and_target):
    X, _, _, _ = features_and_target

    predictions = fitted_pipeline.predict(X.head(7))

    assert predictions.shape == (7,)
    assert np.isfinite(predictions).all()


def test_predict_handles_missing_and_unknown_values(fitted_pipeline, features_and_target):
    X, _, _, _ = features_and_target
    row = X.head(1).copy()
    row["bedrooms"] = np.nan
    row["neighbourhood_cleansed"] = "Atlantis"   # category was not present in train

    prediction = fitted_pipeline.predict(row)

    assert prediction.shape == (1,)
    assert np.isfinite(prediction).all()


def test_pipeline_learns_signal(features_and_target):
    """The model should be noticeably better than a constant: price depends on accommodates."""
    X, y, numeric, categorical = features_and_target
    pipeline = build_pipeline(numeric, categorical)
    pipeline.set_params(model__n_estimators=30)
    pipeline.fit(X, y)

    predictions = pipeline.predict(X)
    mae_model = np.abs(predictions - y).mean()
    mae_constant = np.abs(y.mean() - y).mean()

    assert mae_model < mae_constant

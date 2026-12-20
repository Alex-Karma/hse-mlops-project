"""Tests for saving and loading a Pipeline (pickle) and for train_and_save as a whole."""

import json
import pickle

import numpy as np

from ml_project import training
from ml_project.model import build_pipeline
from tests.conftest import make_listings


def test_pickle_roundtrip_gives_same_predictions(fitted_pipeline, features_and_target, tmp_path):
    X, _, _, _ = features_and_target
    path = tmp_path / "model.pkl"

    with path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    with path.open("rb") as file:
        loaded = pickle.load(file)

    np.testing.assert_allclose(loaded.predict(X), fitted_pipeline.predict(X))
    assert list(loaded.feature_names_in_) == list(X.columns)


def test_train_and_save_creates_artifacts(tmp_path, monkeypatch):
    # Shrink the forest so the test runs instantly
    def small_pipeline(numeric, categorical):
        pipeline = build_pipeline(numeric, categorical)
        pipeline.set_params(model__n_estimators=10)
        return pipeline

    monkeypatch.setattr(training, "build_pipeline", small_pipeline)
    frame = make_listings()

    pipeline, metadata, model_path, metadata_path = training.train_and_save(
        frame, target_column="price", artifact_dir=tmp_path
    )

    assert model_path.is_file() and metadata_path.is_file()
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved["target_column"] == "price"
    assert set(saved["metrics"]) == {"mae", "rmse", "r2"}
    assert saved["split"]["listing_id_overlap"] == 0
    assert "price" not in saved["feature_columns"]

    # The loaded model gives the same predictions on new objects
    with model_path.open("rb") as file:
        loaded = pickle.load(file)
    new_rows = frame.tail(5)[saved["feature_columns"]]
    np.testing.assert_allclose(loaded.predict(new_rows), pipeline.predict(new_rows))
    assert len(loaded.predict(new_rows)) == 5

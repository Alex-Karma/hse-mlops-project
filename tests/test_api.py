"""FastAPI tests: POST /predict via TestClient, without Docker or training on S3."""

import json
import pickle

import pytest
from fastapi.testclient import TestClient

from api.app import app


@pytest.fixture
def client(tmp_path, monkeypatch, fitted_pipeline, features_and_target):
    X, _, numeric, categorical = features_and_target
    model_path = tmp_path / "model.pkl"
    metadata_path = tmp_path / "model_metadata.json"

    with model_path.open("wb") as file:
        pickle.dump(fitted_pipeline, file)
    metadata_path.write_text(json.dumps({
        "target_column": "price",
        "feature_columns": list(X.columns),
        "numeric_columns": numeric,
        "categorical_columns": categorical,
    }), encoding="utf-8")

    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("METADATA_PATH", str(metadata_path))

    # The context manager runs lifespan: the model is loaded from tmp_path
    with TestClient(app) as test_client:
        yield test_client


INSTANCE = {
    "latitude": 51.52815,
    "longitude": -0.07468,
    "accommodates": 6,
    "bathrooms": 1.0,
    "bedrooms": 2.0,
    "beds": 3.0,
    "minimum_nights": 1.0,
    "neighbourhood_cleansed": "Camden",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200


def test_health_reports_loaded_model(client):
    body = client.get("/health").json()
    assert body == {"status": "ok", "model_loaded": True}


def test_predict_single_instance(client):
    response = client.post("/predict", json={"instances": [INSTANCE]})

    assert response.status_code == 200
    body = response.json()
    assert body["target"] == "price"
    assert len(body["predictions"]) == 1
    assert isinstance(body["predictions"][0], float)


def test_predict_batch_returns_prediction_per_instance(client):
    response = client.post("/predict", json={"instances": [INSTANCE] * 3})

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 3


def test_predict_accepts_missing_features(client):
    partial = {"accommodates": 2, "room_type": "Private room"}

    response = client.post("/predict", json={"instances": [partial]})

    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 1


def test_predict_rejects_empty_instances(client):
    response = client.post("/predict", json={"instances": []})
    assert response.status_code == 422


def test_predict_rejects_wrong_payload(client):
    response = client.post("/predict", json={"rows": [INSTANCE]})
    assert response.status_code == 422


def test_startup_fails_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "missing.pkl"))
    monkeypatch.setenv("METADATA_PATH", str(tmp_path / "missing.json"))

    with pytest.raises(RuntimeError, match="Файл модели не найден"):
        with TestClient(app):
            pass

"""FastAPI inference service that loads a pre-trained sklearn Pipeline."""

from __future__ import annotations

import json
import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    instances: list[dict[str, Any]] = Field(
        ..., min_length=1, description="Список объектов с признаками объявления"
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.getenv("MODEL_PATH", "/artifacts/model.pkl"))
    metadata_path = Path(
        os.getenv("METADATA_PATH", "/artifacts/model_metadata.json")
    )

    if not model_path.is_file():
        raise RuntimeError(
            f"Файл модели не найден: {model_path}. "
            "Сначала успешно выполните сервис train."
        )
    if not metadata_path.is_file():
        raise RuntimeError(f"Файл метаданных не найден: {metadata_path}")

    with model_path.open("rb") as file:
        app.state.model = pickle.load(file)
    with metadata_path.open("r", encoding="utf-8") as file:
        app.state.metadata = json.load(file)

    yield


app = FastAPI(
    title="Airbnb Price Prediction API",
    description="Предсказание стоимости аренды с помощью сохранённого sklearn Pipeline",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/")
def hello():
    return {"message": "Airbnb prediction API is running"}


@app.get("/health")
def health():
    loaded = hasattr(app.state, "model") and hasattr(app.state, "metadata")
    return {"status": "ok" if loaded else "not_ready", "model_loaded": loaded}


@app.post("/predict")
def predict(request: PredictRequest):
    if not hasattr(app.state, "model") or not hasattr(app.state, "metadata"):
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")

    feature_columns = app.state.metadata["feature_columns"]
    rows = [
        {column: instance.get(column) for column in feature_columns}
        for instance in request.instances
    ]
    input_frame = pd.DataFrame(rows, columns=feature_columns)

    try:
        predictions = app.state.model.predict(input_frame)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return {
        "target": app.state.metadata["target_column"],
        "predictions": [round(float(value), 2) for value in predictions],
    }

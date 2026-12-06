"""Shared snapshot-aware train/evaluate/save workflow."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .model import build_pipeline, prepare_features


def split_by_snapshot_and_listing_id(
    dataframe: pd.DataFrame,
    train_snapshot: str = "2026-03-21",
    test_snapshot: str = "2026-09-17",
    id_column: str = "listing_id",
    snapshot_column: str = "snapshot_date",
):
    """
    Every ID present in train stays in train. Test rows whose IDs are
    present in train are excluded from test. Other snapshots are ignored.
    """
    required_columns = {id_column, snapshot_column}
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            "Для разделения по снимкам не хватает колонок: "
            + ", ".join(sorted(missing_columns))
        )

    data = dataframe.drop_duplicates().copy()
    data["_snapshot_normalized"] = pd.to_datetime(
        data[snapshot_column], errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    data = data.dropna(subset=[id_column, "_snapshot_normalized"])

    train = data.loc[data["_snapshot_normalized"] == train_snapshot].copy()
    test = data.loc[data["_snapshot_normalized"] == test_snapshot].copy()

    if train.empty:
        raise ValueError(
            f"Не найдены строки для train snapshot_date={train_snapshot}. "
            f"Доступные даты: {sorted(data['_snapshot_normalized'].dropna().unique())}"
        )
    if test.empty:
        raise ValueError(
            f"Не найдены строки для test snapshot_date={test_snapshot}. "
            f"Доступные даты: {sorted(data['_snapshot_normalized'].dropna().unique())}"
        )

    train_ids = pd.Index(train[id_column].drop_duplicates())
    test_ids = pd.Index(test[id_column].drop_duplicates())
    common_ids = train_ids.intersection(test_ids)
    test_only_ids = test_ids.difference(train_ids)

    # Весь train идёт в train. В test остаются только новые для train ID.
    train_df = train.drop(columns=["_snapshot_normalized"])
    test_df = test.loc[
        test[id_column].isin(test_only_ids)
    ].drop(columns=["_snapshot_normalized"])

    train_ids = pd.Index(train_df[id_column].drop_duplicates())
    test_ids = pd.Index(test_df[id_column].drop_duplicates())
    overlap = train_ids.intersection(test_ids)
    if len(overlap) > 0:
        raise RuntimeError(f"Обнаружено пересечение listing_id: {list(overlap[:5])}")

    if train_df.empty or test_df.empty:
        raise ValueError(
            "После разделения одна из выборок оказалась пустой. "
            "Проверьте наличие уникальных listing_id в снимках."
        )

    split_info = {
        "train_snapshot": train_snapshot,
        "test_snapshot": test_snapshot,
        "train_rows_before_target_cleaning": int(len(train_df)),
        "test_rows_before_target_cleaning": int(len(test_df)),
        "train_listing_ids": int(train_df[id_column].nunique()),
        "test_listing_ids": int(test_df[id_column].nunique()),
        "common_listing_ids_excluded_from_test": int(len(common_ids)),
        "test_only_listing_ids": int(len(test_only_ids)),
        "listing_id_overlap": int(len(overlap)),
        "ignored_snapshots": sorted(
            set(data["_snapshot_normalized"].dropna().unique())
            - {train_snapshot, test_snapshot}
        ),
    }

    return train_df, test_df, split_info


def train_and_save(
    dataframe: pd.DataFrame,
    target_column: str = "price",
    artifact_dir: str | Path = "artifacts",
    train_snapshot: str = "2026-03-21",
    test_snapshot: str = "2026-09-17",
    random_state: int = 42,
):
    """Fit on the train snapshot, evaluate on test and save artifacts."""
    train_df, test_df, split_info = split_by_snapshot_and_listing_id(
        dataframe=dataframe,
        train_snapshot=train_snapshot,
        test_snapshot=test_snapshot,
    )

    X_train, y_train, numeric_columns, categorical_columns = prepare_features(
        train_df, target_column=target_column
    )
    X_test, y_test, _, _ = prepare_features(
        test_df, target_column=target_column
    )

    X_test = X_test.reindex(columns=X_train.columns)

    if X_train.empty or X_test.empty:
        raise ValueError("После очистки целевой переменной train или test пуст.")

    pipeline = build_pipeline(numeric_columns, categorical_columns)
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
    }

    split_info["train_rows"] = int(len(X_train))
    split_info["test_rows"] = int(len(X_test))

    metadata = {
        "target_column": target_column,
        "feature_columns": list(X_train.columns),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "metrics": metrics,
        "rows_used": int(len(X_train) + len(X_test)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "random_state": random_state,
        "model_type": "RandomForestRegressor",
        "split": split_info,
    }

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)

    model_path = artifact_path / "model.pkl"
    metadata_path = artifact_path / "model_metadata.json"

    with model_path.open("wb") as file:
        pickle.dump(pipeline, file)

    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return pipeline, metadata, model_path, metadata_path

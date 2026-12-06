"""Train the Inside Airbnb regression Pipeline from S3 and save model.pkl."""

import os

from ml_project.data import load_dataset_from_env
from ml_project.training import train_and_save


def main():
    target_column = os.getenv("TARGET_COLUMN", "price")
    artifact_dir = os.getenv("ARTIFACT_DIR", "/artifacts")
    train_snapshot = os.getenv("TRAIN_SNAPSHOT", "2026-03-21")
    test_snapshot = os.getenv("TEST_SNAPSHOT", "2026-09-17")

    dataframe = load_dataset_from_env()
    print(f"Загружено строк: {len(dataframe)}; колонок: {len(dataframe.columns)}")
    print(f"Целевая переменная: {target_column}")
    print(f"Train snapshot: {train_snapshot}; test snapshot: {test_snapshot}")

    _, metadata, model_path, metadata_path = train_and_save(
        dataframe=dataframe,
        target_column=target_column,
        artifact_dir=artifact_dir,
        train_snapshot=train_snapshot,
        test_snapshot=test_snapshot,
    )

    print("Разделение:")
    for key, value in metadata["split"].items():
        print(f"  {key}: {value}")

    print("Метрики на тестовой выборке:")
    for metric, value in metadata["metrics"].items():
        print(f"  {metric}: {value:.4f}")
    print(f"Pipeline сохранён: {model_path}")
    print(f"Метаданные сохранены: {metadata_path}")


if __name__ == "__main__":
    main()

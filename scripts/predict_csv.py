"""Price predictions on current S3 data - input for the Streamlit app.

python scripts/predict_csv.py
"""

import argparse
import json
import os
import pickle
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ml_project.data import load_dataset_from_env
from ml_project.training import split_by_snapshot_and_listing_id

KEEP_COLUMNS = ["listing_id", "snapshot_date", "price"]


def predict_frame(part: pd.DataFrame, pipeline, features: list[str]) -> pd.DataFrame:
    """Prediction for a sample (one record per listing_id)."""
    if "listing_id" in part.columns:
        part = part.drop_duplicates(subset=["listing_id"])
    result = part[[column for column in KEEP_COLUMNS if column in part.columns]].copy()
    result["prediction"] = pipeline.predict(part.reindex(columns=features))
    return result


def main():
    parser = argparse.ArgumentParser(description="Price predictions for two snapshots from S3")
    parser.add_argument("--base-snapshot", default=os.getenv("TRAIN_SNAPSHOT", "2026-03-21"))
    parser.add_argument("--new-snapshot", default=os.getenv("TEST_SNAPSHOT", "2026-09-17"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.pkl"))
    parser.add_argument("--metadata", type=Path, default=Path("artifacts/model_metadata.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("predictions"))
    args = parser.parse_args()

    for path in (args.model, args.metadata):
        if not path.is_file():
            parser.error(f"Файл не найден: {path}. Сначала обучите модель (02_pipeline.ipynb или train.py)")

    with args.model.open("rb") as file:
        pipeline = pickle.load(file)
    features = json.loads(args.metadata.read_text(encoding="utf-8"))["feature_columns"]

    data = load_dataset_from_env()  # S3 via boto3; keys are taken from the environment / .env
    print(f"Загружено строк: {len(data)}")

    # Same split as during training: IDs from the base snapshot don't end up in the new sample
    base_df, new_df, info = split_by_snapshot_and_listing_id(
        data, train_snapshot=args.base_snapshot, test_snapshot=args.new_snapshot
    )
    print(f"Исключено из новой выборки (ID есть в базовой): {info['common_listing_ids_excluded_from_test']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, part in (("base", base_df), ("new", new_df)):
        result = predict_frame(part, pipeline, features)
        path = args.output_dir / f"{name}_predictions.csv"
        result.to_csv(path, index=False)
        print(f"{name}: {len(result)} строк -> {path}")


if __name__ == "__main__":
    main()

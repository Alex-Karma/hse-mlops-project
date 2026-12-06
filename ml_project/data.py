"""Read training data from an S3-compatible object store (S3 first)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import boto3
import pandas as pd
from botocore.exceptions import BotoCoreError, ClientError
from dotenv import load_dotenv


load_dotenv()


def create_s3_client(
    endpoint_url: Optional[str] = None,
    region_name: Optional[str] = None,
):
    """Create a boto3 S3 client using environment-based credentials."""
    endpoint_url = endpoint_url or os.getenv(
        "S3_ENDPOINT_URL", "https://storage.yandexcloud.net"
    )
    region_name = region_name or os.getenv("S3_REGION", "ru-central1")

    access_key = os.getenv("AWS_ACCESS_KEY_ID")
    secret_key = os.getenv("AWS_SECRET_ACCESS_KEY")

    client_kwargs = {"region_name": region_name}
    if endpoint_url:
        client_kwargs["endpoint_url"] = endpoint_url
    if access_key:
        client_kwargs["aws_access_key_id"] = access_key
    if secret_key:
        client_kwargs["aws_secret_access_key"] = secret_key

    return boto3.client("s3", **client_kwargs)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    """Parse s3://bucket/key into a (bucket, key) pair."""
    if not uri.startswith("s3://"):
        raise ValueError("S3_URI должен иметь формат s3://bucket/path/to/file.csv")

    path = uri[5:]
    bucket, separator, key = path.partition("/")
    if not bucket or not separator or not key:
        raise ValueError("S3_URI должен содержать и bucket, и key")
    return bucket, key


def read_s3_csv(bucket: str, key: str, client=None) -> pd.DataFrame:
    """Read a CSV object directly from S3 and return a pandas DataFrame."""
    s3 = client if client is not None else create_s3_client()
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def read_data(
    bucket: str,
    key: str,
    local_path: Optional[str | Path] = None,
    client=None,
) -> pd.DataFrame:
    """Try S3 first; optionally fall back to a local CSV on access/network errors."""
    try:
        return read_s3_csv(bucket, key, client=client)
    except (BotoCoreError, ClientError, OSError) as error:
        if local_path is None or str(local_path).strip() == "":
            raise

        path = Path(local_path)
        if not path.is_file():
            raise FileNotFoundError(f"Локальный CSV не найден: {path}") from error

        print(
            f"Не удалось прочитать S3 ({type(error).__name__}: {error}). "
            f"Переключаемся на локальный файл: {path}"
        )
        return pd.read_csv(path)


def load_dataset_from_env() -> pd.DataFrame:
    """Load the configured dataset from S3, with an optional local fallback."""
    s3_uri = os.getenv("S3_URI", "").strip()
    if s3_uri:
        bucket, key = parse_s3_uri(s3_uri)
    else:
        bucket = os.getenv("S3_BUCKET", "mlops26-course-bucket")
        key = os.getenv("S3_KEY", "prepared/train.csv")

    local_path = os.getenv("LOCAL_DATA_PATH", "").strip() or None
    print(f"Источник данных: s3://{bucket}/{key}")
    return read_data(bucket, key, local_path=local_path)

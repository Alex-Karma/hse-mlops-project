"""Data reading and preparation tests: S3 is replaced by a mock object."""

import io
from unittest.mock import MagicMock

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from ml_project import data as data_module
from ml_project.data import parse_s3_uri, read_data, read_s3_csv
from ml_project.model import prepare_features
from ml_project.training import split_by_snapshot_and_listing_id

CSV_TEXT = "listing_id,price\n1,100\n2,200\n"


def fake_s3_client(csv_text: str = CSV_TEXT) -> MagicMock:
    client = MagicMock()
    client.get_object.return_value = {"Body": io.BytesIO(csv_text.encode())}
    return client


def test_parse_s3_uri():
    assert parse_s3_uri("s3://my-bucket/prepared/listings.csv") == (
        "my-bucket", "prepared/listings.csv",
    )


@pytest.mark.parametrize("bad_uri", ["http://x/y.csv", "s3://bucket", "s3:///key"])
def test_parse_s3_uri_rejects_bad_values(bad_uri):
    with pytest.raises(ValueError):
        parse_s3_uri(bad_uri)


def test_read_s3_csv_uses_bucket_and_key():
    client = fake_s3_client()

    frame = read_s3_csv("bucket", "key.csv", client=client)

    client.get_object.assert_called_once_with(Bucket="bucket", Key="key.csv")
    assert frame.shape == (2, 2)
    assert frame["price"].tolist() == [100, 200]


def test_read_data_falls_back_to_local_csv(tmp_path):
    local = tmp_path / "listings.csv"
    local.write_text(CSV_TEXT)
    client = MagicMock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "AccessDenied", "Message": "denied"}}, "GetObject"
    )

    frame = read_data("bucket", "key.csv", local_path=local, client=client)

    assert len(frame) == 2


def test_read_data_raises_without_fallback():
    client = MagicMock()
    client.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "missing"}}, "GetObject"
    )

    with pytest.raises(ClientError):
        read_data("bucket", "key.csv", client=client)


def test_load_dataset_from_env_reads_s3_uri(monkeypatch):
    client = fake_s3_client()
    monkeypatch.setenv("S3_URI", "s3://env-bucket/env/key.csv")
    monkeypatch.delenv("LOCAL_DATA_PATH", raising=False)
    monkeypatch.setattr(data_module, "create_s3_client", lambda *a, **k: client)

    frame = data_module.load_dataset_from_env()

    client.get_object.assert_called_once_with(Bucket="env-bucket", Key="env/key.csv")
    assert len(frame) == 2


def test_prepare_features_drops_service_columns(listings):
    X, y, numeric, categorical = prepare_features(listings, "price")

    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns
    assert len(X) == len(y)
    assert set(categorical) == {"neighbourhood_cleansed", "property_type", "room_type"}
    assert "latitude" in numeric


def test_prepare_features_cleans_target(listings):
    dirty = listings.copy()
    dirty["price"] = dirty["price"].astype(object)
    dirty.loc[0, "price"] = "$1,250.00"   # string with symbols
    dirty.loc[1, "price"] = None          # missing value
    dirty.loc[2, "price"] = -5            # invalid price

    _, y, _, _ = prepare_features(dirty, "price")

    assert len(y) == len(listings) - 2
    assert (y > 0).all()
    assert 1250.0 in y.tolist()


def test_prepare_features_requires_target(listings):
    with pytest.raises(ValueError, match="price"):
        prepare_features(listings.drop(columns=["price"]), "price")


def test_split_has_no_listing_overlap(listings):
    # Some March listings reappear in September — they must be removed from test
    repeated = listings[listings["snapshot_date"] == "2026-03-21"].head(5).copy()
    repeated["snapshot_date"] = "2026-09-17"
    frame = pd.concat([listings, repeated], ignore_index=True)

    train, test, info = split_by_snapshot_and_listing_id(frame)

    assert set(train["listing_id"]).isdisjoint(set(test["listing_id"]))
    assert info["common_listing_ids_excluded_from_test"] == 5
    assert info["listing_id_overlap"] == 0
    assert len(train) == 60 and len(test) == 20


def test_split_requires_snapshot_columns(listings):
    with pytest.raises(ValueError, match="snapshot_date"):
        split_by_snapshot_and_listing_id(listings.drop(columns=["snapshot_date"]))


def test_split_unknown_snapshot_raises(listings):
    with pytest.raises(ValueError, match="train snapshot"):
        split_by_snapshot_and_listing_id(listings, train_snapshot="1999-01-01")

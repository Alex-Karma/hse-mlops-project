"""Feature preparation and sklearn Pipeline for Airbnb price prediction."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def prepare_features(dataframe: pd.DataFrame, target_column: str = "price"):
    """Removes duplicates, separates the target and metadata columns, and splits features by data type."""
    data = dataframe.drop_duplicates().copy()

    if target_column not in data.columns:
        raise ValueError(f"В данных нет целевой колонки '{target_column}'")

    data[target_column] = pd.to_numeric(
        data[target_column]
        .astype("string")
        .str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )
    data = data.dropna(subset=[target_column])
    data = data[data[target_column] > 0]

    # В каждом снимке оставляем только одну запись на listing_id.
    # Разделение на снимки выполняется раньше, поэтому один ID не может
    # оказаться одновременно в train и test.
    if "listing_id" in data.columns:
        data = data.drop_duplicates(subset=["listing_id"])

    y = data[target_column]

    # Эти поля нужны для разбиения по снимкам и контроля пересечения объектов,
    # но не являются признаками для предсказания цены.
    excluded_columns = [
        column
        for column in [target_column, "listing_id", "snapshot_date"]
        if column in data.columns
    ]
    X = data.drop(columns=excluded_columns)

    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(include="object").columns.tolist()

    X = X[numeric_columns + categorical_columns].copy()

    return X, y, numeric_columns, categorical_columns


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Imputes missing values and encodes categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numbers", numeric_pipeline, numeric_columns),
            ("categories", categorical_pipeline, categorical_columns),
        ]
    )


def build_regressor() -> RandomForestRegressor:
    """Creates a random forest regressor for price prediction."""
    return RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )


def build_pipeline(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> Pipeline:
    """Combines preprocessing and the model into a single sklearn Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessing", build_preprocessor(numeric_columns, categorical_columns)),
            ("model", build_regressor()),
        ]
    )

"""Prediction analysis functions for the Streamlit app."""

from __future__ import annotations

import numpy as np
import pandas as pd

PREDICTION_CANDIDATES = ("prediction", "predicted_price", "y_pred")


def find_prediction_column(frame: pd.DataFrame) -> str | None:
    """Prediction column: by a typical name, otherwise the first numeric one."""
    lowered = {str(column).lower(): column for column in frame.columns}
    for name in PREDICTION_CANDIDATES:
        if name in lowered:
            return lowered[name]
    numeric = frame.select_dtypes(include="number").columns
    return numeric[0] if len(numeric) else None


def clean_values(values: pd.Series) -> pd.Series:
    """Converts to numbers and drops missing values."""
    return pd.to_numeric(values, errors="coerce").dropna().astype(float)


def summarize(values: pd.Series) -> dict[str, float]:
    """Basic distribution statistics for predictions."""
    raw_count = int(len(values))
    clean = clean_values(values)
    if clean.empty:
        raise ValueError("В выбранной колонке нет числовых значений")
    return {
        "объектов": raw_count,
        "пропусков": raw_count - int(len(clean)),
        "среднее": float(clean.mean()),
        "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
        "min": float(clean.min()),
        "p25": float(clean.quantile(0.25)),
        "медиана": float(clean.median()),
        "p75": float(clean.quantile(0.75)),
        "p95": float(clean.quantile(0.95)),
        "max": float(clean.max()),
    }


def summary_table(samples: dict[str, pd.Series]) -> pd.DataFrame:
    """Statistics table: rows are metrics, columns are samples."""
    return pd.DataFrame({name: summarize(values) for name, values in samples.items()})


def histogram_frame(
    samples: dict[str, pd.Series],
    bins: int = 30,
    clip: tuple[float, float] = (0.01, 0.99),
) -> pd.DataFrame:
    """Histograms on shared intervals.

    The bar height is the share of objects in the sample, so samples of
    different sizes can be compared. Extreme tails (1% on each side by
    default) are clipped so rare outliers don't stretch the axis.
    """
    cleaned = {name: clean_values(values) for name, values in samples.items()}
    pooled = pd.concat(cleaned.values())
    low, high = pooled.quantile(clip[0]), pooled.quantile(clip[1])
    if low == high:
        high = low + 1.0
    edges = np.linspace(low, high, bins + 1)

    parts = []
    for name, values in cleaned.items():
        inside = values[(values >= low) & (values <= high)]
        counts, _ = np.histogram(inside, bins=edges)
        parts.append(pd.DataFrame({
            "sample": name,
            "start": edges[:-1],
            "end": edges[1:],
            "share": counts / max(len(values), 1),
        }))
    return pd.concat(parts, ignore_index=True)


def population_stability_index(base: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """PSI between the base and new samples; edges are base quantiles."""
    base_values = clean_values(base).to_numpy()
    new_values = clean_values(new).to_numpy()
    edges = np.unique(np.quantile(base_values, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    eps = 1e-6
    base_share = np.histogram(base_values, bins=edges)[0] / len(base_values) + eps
    new_share = np.histogram(new_values, bins=edges)[0] / len(new_values) + eps
    return float(np.sum((new_share - base_share) * np.log(new_share / base_share)))


def drift_verdict(psi: float) -> str:
    """Common PSI guidelines (a rule of thumb, not a strict test)."""
    if psi < 0.1:
        return "распределения почти не отличаются"
    if psi < 0.25:
        return "умеренный сдвиг"
    return "сильный сдвиг"


def regression_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """MAE, RMSE и R² для выборки с истинными ответами."""
    frame = pd.DataFrame({
        "true": pd.to_numeric(y_true, errors="coerce"),
        "pred": pd.to_numeric(y_pred, errors="coerce"),
    }).dropna()
    if frame.empty:
        raise ValueError("Нет строк с истинным ответом и предсказанием")
    error = frame["pred"] - frame["true"]
    total = ((frame["true"] - frame["true"].mean()) ** 2).sum()
    r2 = float(1 - (error ** 2).sum() / total) if total > 0 else float("nan")
    return {
        "MAE": float(error.abs().mean()),
        "RMSE": float(np.sqrt((error ** 2).mean())),
        "R²": r2,
    }

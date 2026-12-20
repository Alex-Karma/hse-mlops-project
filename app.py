"""Streamlit app: comparing predictions from the base and new samples.

Run: streamlit run app.py
Prediction files are created by the script: python scripts/predict_csv.py
"""

import altair as alt
import pandas as pd
import streamlit as st

from ml_project.analysis import (
    drift_verdict,
    find_prediction_column,
    histogram_frame,
    population_stability_index,
    regression_metrics,
    summary_table,
)

BASE_NAME, NEW_NAME = "Базовая", "Новая"
COLORS = alt.Scale(domain=[BASE_NAME, NEW_NAME], range=["#4c78a8", "#f58518"])

TRUE_COLUMN = "price"

st.set_page_config(page_title="Анализ предсказаний", layout="wide")
st.title("Анализ предсказаний модели")
st.caption("Сравнение распределения предсказаний базовой и новой выборок")

# ------------------------------------------------------------ file loading
left, right = st.columns(2)
base_file = left.file_uploader("Базовая выборка (CSV)", type=["csv"])
new_file = right.file_uploader("Новая выборка (CSV)", type=["csv"])

if base_file is None or new_file is None:
    st.info(
        "Загрузите два CSV с колонкой `prediction`. "
        "Получить их можно командой `python scripts/predict_csv.py` "
        "(файлы появятся в папке `predictions/`)."
    )
    st.stop()


def read_csv(file, label: str) -> pd.DataFrame:
    try:
        frame = pd.read_csv(file)
    except (ValueError, UnicodeError, pd.errors.ParserError) as error:
        st.error(f"{label}: не удалось прочитать CSV ({error})")
        st.stop()
    if frame.empty:
        st.warning(f"{label}: в таблице нет строк.")
        st.stop()
    return frame


base_df = read_csv(base_file, BASE_NAME)
new_df = read_csv(new_file, NEW_NAME)

column = find_prediction_column(base_df)
if column is None or column not in new_df.columns:
    st.error("В обоих файлах нужна одна и та же числовая колонка с предсказаниями (`prediction`).")
    st.stop()

samples = {BASE_NAME: base_df[column], NEW_NAME: new_df[column]}
try:
    summary = summary_table(samples)
except ValueError as error:
    st.error(str(error))
    st.stop()

# ------------------------------------------------------------ metrics
psi = population_stability_index(samples[BASE_NAME], samples[NEW_NAME])

c1, c2, c3, c4 = st.columns(4)
c1.metric("Объектов (базовая / новая)", f"{len(base_df)} / {len(new_df)}")
mean_base, mean_new = summary.loc["среднее", BASE_NAME], summary.loc["среднее", NEW_NAME]
c2.metric("Среднее предсказание", f"{mean_new:.2f}", f"{mean_new - mean_base:+.2f} к базовой")
median_base, median_new = summary.loc["медиана", BASE_NAME], summary.loc["медиана", NEW_NAME]
c3.metric("Медиана предсказания", f"{median_new:.2f}", f"{median_new - median_base:+.2f} к базовой")
c4.metric("PSI", f"{psi:.3f}", drift_verdict(psi), delta_color="off")
st.caption("PSI < 0.1 - выборки почти одинаковы, 0.1–0.25 - умеренный сдвиг, > 0.25 - сильный (эмпирические ориентиры).")

# ------------------------------------------------------------ quality metrics
st.subheader("Метрики качества")

frames_with_truth = {}
for name, frame in ((BASE_NAME, base_df), (NEW_NAME, new_df)):
    if TRUE_COLUMN in frame.columns and column in frame.columns:
        frames_with_truth[name] = frame

if not frames_with_truth:
    st.info(
        f"В загруженных файлах нет колонки `{TRUE_COLUMN}` - "
        "метрики качества (MAE, RMSE, R²) не рассчитаны."
    )
else:
    quality = {}
    for name, frame in frames_with_truth.items():
        try:
            quality[name] = regression_metrics(frame[TRUE_COLUMN], frame[column])
        except ValueError as error:
            st.warning(f"{name}: {error}")

    if quality:
        metrics = ["MAE", "RMSE", "R²"]
        q_cols = st.columns(len(metrics))
        for i, metric in enumerate(metrics):
            base_val = quality.get(BASE_NAME, {}).get(metric)
            new_val = quality.get(NEW_NAME, {}).get(metric)
            if new_val is None:
                continue
            delta = None
            if base_val is not None:
                delta = f"{new_val - base_val:+.2f} к базовой"
            # для R² рост - это хорошо, для ошибок - плохо
            delta_color = "normal" if metric == "R²" else "inverse"
            q_cols[i].metric(
                metric,
                f"{new_val:.3f}",
                delta,
                delta_color=delta_color,
            )
        st.caption(
            "Метрики рассчитаны по строкам, где есть и истинный ответ (`price`), и предсказание. "
            "Для MAE/RMSE меньше - лучше, для R² больше - лучше."
        )

# ------------------------------------------------------------ charts
hist = histogram_frame(samples)
histogram = (
    alt.Chart(hist)
    .mark_bar(opacity=0.55)
    .encode(
        x=alt.X("start:Q", title=column),
        x2="end:Q",
        y=alt.Y("share:Q", title="Доля объектов", stack=None),
        color=alt.Color("sample:N", scale=COLORS, title="Выборка"),
    )
    .properties(title="Распределение предсказаний (хвосты 1% обрезаны)", height=300)
)

long = pd.concat(
    [pd.DataFrame({"sample": name, "value": pd.to_numeric(values, errors="coerce")})
     for name, values in samples.items()]
).dropna()
boxplot = (
    alt.Chart(long)
    .mark_boxplot(extent="min-max")
    .encode(
        x=alt.X("sample:N", title=None),
        y=alt.Y("value:Q", title=column),
        color=alt.Color("sample:N", scale=COLORS, legend=None),
    )
    .properties(title="Ящик с усами", height=300)
)

g1, g2 = st.columns(2)
g1.altair_chart(histogram)
g2.altair_chart(boxplot)

st.subheader("Статистики")
st.dataframe(summary.style.format("{:.2f}"))

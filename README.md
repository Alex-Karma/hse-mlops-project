# Курсовой проект по ML/DLOps

Решение задачи регрессии: предсказываю цену проживания в объявлении Airbnb (`price`) по характеристикам жилья.

На текущем этапе реализованы чтение данных из S3, подготовка признаков, обучение модели и оценка качества.

## Данные

Используется CSV Airbnb. Данные читаются напрямую из S3-совместимого хранилища через `boto3` (`get_object` и `response["Body"]`). Для локального запуска ноутбука можно указать резервный файл `data/listings.csv`.

Настройки S3 по умолчанию:

- bucket: `mlops26-course-bucket`;
- key: `prepared/listings.csv`;
- endpoint: `https://storage.yandexcloud.net`;
- region: `ru-central1`.

Целевая колонка - `price`.

### Подготовка данных и разделение

В датасете есть три снимка:

- `2026-03-21` - train;
- `2026-06-19` - валидация (не используется на текущем этапе);
- `2026-09-17` - test.

В train остаются мартовские объявления. В test попадают только сентябрьские `listing_id`, которых нет в мартовском снимке. Если ID встречается в обоих снимках, он остаётся в train, а сентябрьская запись исключается из test. Поэтому пересечения `listing_id` между выборками нет.

Перед обработкой удаляются полные дубликаты. Внутри каждой выборки оставляется одна запись на `listing_id`. Колонки `listing_id` и `snapshot_date` нужны для разделения данных, поэтому в модель не передаются. Остальные признаки делятся по типу: числовые колонки идут в числовую обработку, `object` - в категориальную.

## Установка окружения

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

Установка зависимостей:

```bash
python -m pip install --upgrade pip
pip install -r requirements-dev.txt
```

Создать `.env` на основе `.env.example` и указать свои реквизиты.

`S3_URI` можно оставить пустым. Если он заполнен, используется полный адрес `s3://bucket/key`. Реальные ключи нельзя добавлять в Git. Локальный CSV используется только как резервный источник для ноутбука; основной источник - S3.

## Что сделано

### Ноутбуки

В `01_training.ipynb` реализовано базовое обучение с раздельной предобработкой и моделью:

1. загрузка `.env` и подключение к S3;
2. чтение CSV;
3. разделение на мартовский train и сентябрьский test без пересечения ID;
4. подготовка числовых и категориальных признаков;
5. заполнение пропусков через `SimpleImputer`, масштабирование числовых признаков через `StandardScaler` и кодирование категориальных через `OneHotEncoder`;
6. обучение `RandomForestRegressor`;
7. расчёт MAE, RMSE и R² на тестовой и тренировачной выборке.

В `02_pipeline.ipynb` те же шаги собраны в единый объект:

- числовые признаки: заполнение пропусков медианой и `StandardScaler`;
- категориальные признаки: заполнение пропусков и `OneHotEncoder(handle_unknown="ignore")`;
- модель: `RandomForestRegressor`.

Pipeline обучается вызовом `pipeline.fit(X_train, y_train)`. Поэтому imputer, scaler и encoder настраиваются только на тренировачные данных. Тестовые данные используются только для получения предсказаний и расчёта MAE, RMSE и R².

После обучения Pipeline сохраняется через `pickle` в `artifacts/model.pkl`. Метаданные сохраняются в `artifacts/model_metadata.json`. Затем модель загружается обратно через `pickle.load`, и на test повторно выполняется `predict` без обучения.

### Docker Batch

Обучение из ноутбука перенесено в `train.py`. Скрипт загружает CSV из S3, выполняет разделение по снимкам, обучает Pipeline, считает метрики и сохраняет:

- `/artifacts/model.pkl` - обученный Pipeline;
- `/artifacts/model_metadata.json` - целевую колонку, список признаков, метрики и сведения о разделении.

`Dockerfile.train` собирает образ с Python и зависимостями и запускает `python train.py`. В `compose.yaml` пока настроен только сервис `train`, подключённый к именованному volume `model_data`.

Собрать билд и создать образ:

```bash
docker compose build train
```

Запустить обучение руками (создать pkl модели):

```bash
docker compose up train
```

Проверить статус и логи:

```bash
docker compose ps -a
docker compose logs train
docker volume ls
```

Очистка перед повторным запуском с нуля:
```bash
docker compose down -v --remove-orphans
```

После успешного выполнения контейнер завершается с кодом `0`, а модель остаётся в volume. Локальный CSV в Docker не передаётся: контейнер обучения читает данные из S3.

### Docker API

`api/app.py` - FastAPI-приложение. При старте оно загружает `model.pkl` и `model_metadata.json` из `/artifacts`. Обучение внутри API не выполняется.

`POST /predict` принимает JSON с массивом `instances`. Каждый объект содержит исходные признаки объявления. API формирует DataFrame в порядке признаков, сохранённом в метаданных, и передаёт его в Pipeline.

`Dockerfile.api` собирает отдельный образ API. Оба сервиса используют один volume `model_data`. В `compose.yaml` у API задано условие `depends_on: train` с `condition: service_completed_successfully`, поэтому API запускается после успешного завершения обучения.

Запустить весь проект:

```bash
docker compose up --build
```

После запуска API доступен по адресу `http://localhost:8000`, Swagger - `http://localhost:8000/docs`.

Проверка состояния:

```bash
http://localhost:8000/health
```

Пример запроса predict в Swagger:

```bash
{
  "instances": [
    {
      "latitude": 51.52815,
      "longitude": -0.07468,
      "accommodates": 6,
      "bathrooms": 1.0,
      "bedrooms": 2.0,
      "beds": 3.0,
      "minimum_nights": 1.0,
      "neighbourhood_cleansed": "Tower Hamlets",
      "property_type": "Entire rental unit",
      "room_type": "Entire home/apt"
    }
  ]
}
```

В запросе нужно передавать признаки, которые использовались при обучении. Их точный список находится в `model_metadata.json`. Пример показывает формат запроса; предсказанное значение зависит от обученной модели.

Остановить контейнеры:

```bash
docker compose down
```

Удалить контейнеры и volume с моделью:

```bash
docker compose down -v
```

### MLFlow

В `03_mlflow.ipynb` реализовано логирование экспериментов с помощью MLflow:

1. настройка локального хранилища MLflow с использованием SQLite;
2. создание эксперимента для сравнения моделей;
3. обучение `RandomForestRegressor` с разными наборами гиперпараметров;
4. логирование параметров моделей, метрик MAE, RMSE и R²;
5. сохранение обученного Pipeline в качестве артефакта MLflow вместе с `signature` и примером входных данных;
6. проведение нескольких запусков (`runs`) для сравнения результатов;
7. получение таблицы экспериментов через `mlflow.search_runs()` и выбор лучшей модели по значению r2;
8. загрузка сохранённой модели из MLflow и проверка её предсказаний на тестовой выборке.

### Тестирование (pytest)

Тесты лежат в `tests/` и запускаются локально без реального S3, Docker, MLflow-сервера и полного обучения: данные синтетические и маленькие, обращения к S3 заменены mock-объектами (`unittest.mock`).

| Файл | Что проверяет |
|---|---|
| `tests/conftest.py` | небольшой датасет с двумя снимками и пропусками, обученный на нём Pipeline |
| `tests/test_data.py` | чтение из S3 по bucket/key и `s3://` URI (mock `boto3`), fallback на локальный CSV, очистка целевой переменной, `prepare_features`, разделение по снимкам без пересечения `listing_id` |
| `tests/test_pipeline.py` | структура Pipeline, отсутствие NaN после предобработки, число колонок после `ColumnTransformer`, импутер учится только на train, число предсказаний, неизвестные категории и пропуски на входе |
| `tests/test_persistence.py` | `pickle.dump` / `pickle.load` Pipeline и совпадение предсказаний, `train_and_save` в `tmp_path` с проверкой `model.pkl` и `model_metadata.json` |
| `tests/test_api.py` | `POST /predict` через `fastapi.testclient.TestClient`: один объект, пакет, неполные признаки, ошибки валидации 422, `/health`, ошибка старта без модели |

Настройки pytest находятся в `pytest.ini` (`pythonpath = .`, каталог `tests/`).

Запуск тестов:
```bash
python -m pytest
```

### CI: GitHub Actions

Workflow `.github/workflows/tests.yml` запускается при каждом `push` и `pull_request`:

1. скачивает репозиторий (`actions/checkout`);
2. устанавливает Python 3.11 (`actions/setup-python`, кэш pip);
3. ставит зависимости из `requirements-test.txt`;
4. запускает `python -m pytest`.

`requirements-test.txt` - облегчённый список зависимостей только для тестов (без `mlflow`, `jupyter`, `uvicorn`), поэтому установка в CI быстрая.

### Streamlit: анализ предсказаний

Локальное приложение `app.py` сравнивает распределения предсказаний **базовой** и **новой** выборок.

**1. Получить прогнозы на актуальных данных.** Скрипт читает датасет напрямую из S3 (те же переменные окружения и `.env`, что у `train.py`), делит его на два снимка функцией `split_by_snapshot_and_listing_id` (как при обучении, без повторов `listing_id`) и считает `price` обученным Pipeline:

```bash
python scripts/predict_csv.py
```

Нужны `artifacts/model.pkl` и `artifacts/model_metadata.json` (создаются в `02_pipeline.ipynb` или `train.py`). Результат:

- `predictions/base_predictions.csv` - снимок `TRAIN_SNAPSHOT` (базовая выборка);
- `predictions/new_predictions.csv` - снимок `TEST_SNAPSHOT`, в который попадают только `listing_id`, которых нет в базовой выборке.

Колонки файлов: `listing_id`, `snapshot_date`, `price` (если есть в данных) и `prediction`.

**2. Запустить приложение.**

```bash
streamlit run app.py
```

Приложение открывается на `http://localhost:8501`. Сначала оно просит загрузить два CSV (базовый и новый), и только после этого показывает результаты:

- число объектов, среднее и медиану предсказаний, PSI (PSI < 0.1 - сдвига почти нет, 0.1–0.25 - умеренный, > 0.25 - сильный; это эмпирические ориентиры);
- метрики качества: MAE, RMSE и r2;
- **гистограмму** предсказаний двух выборок на общих интервалах (доли объектов);
- **ящик с усами** для каждой выборки;
- таблицу статистик (среднее, std, min, квартили, p95, max).

В CSV нужна числовая колонка `prediction`. Расчёты вынесены в `ml_project/analysis.py` и проверяются `tests/test_analysis.py`.

## Структура на текущем этапе

```text
.
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── 03_mlflow.ipynb
├── app.py
├── ml_project/
│   ├── __init__.py
│   ├── analysis.py
│   ├── data.py
│   └── model.py
│   └── training.py
├── train.py
├── api/
│   ├── __init__.py
│   └── app.py
├── scripts/
│   └── predict_csv.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   ├── test_pipeline.py
│   ├── test_persistence.py
│   └── test_api.py
├── .github/
│   └── workflows/
│       └── tests.yml
├── pytest.ini
├── Dockerfile.train
├── Dockerfile.api
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
├── requirements-test.txt
├── requirements-app.txt
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
└── LICENSE
```

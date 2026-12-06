# Курсовой проект по ML/DLOps

Решение задачи регрессии: предсказываю цену проживания в объявлении Airbnb (`price`) по характеристикам жилья.

На текущем этапе реализованы чтение данных из S3, подготовка признаков, обучение модели и оценка качества.

## Данные

Используется CSV Inside Airbnb. Данные читаются напрямую из S3-совместимого хранилища через `boto3` (`get_object` и `response["Body"]`). Для локального запуска ноутбука можно указать резервный файл `data/listings.csv`.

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

## Структура на текущем этапе

```text
.
├── 01_training.ipynb
├── 02_pipeline.ipynb
├── ml_project/
│   ├── __init__.py
│   ├── data.py
│   └── model.py
│   └── training.py
├── train.py
├── Dockerfile.train
├── compose.yaml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
├── .gitignore
├── .dockerignore
└── README.md
└── LICENSE
```

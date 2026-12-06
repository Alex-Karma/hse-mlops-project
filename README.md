# \# MLOps

# 

# Курсовой проект по ML/DLOps





# \## Установка окружения

# 

# Вариант с conda:

# 

# ```bash

# conda create -n mlops26 python=3.11 -y

# conda activate mlops26

# conda install jupyterlab ipykernel pandas boto3 -y

# python -m ipykernel install --user --name mlops26

# ```





# pip install boto3 pandas





# \## Задача ДЗ1 пункт 1

# 

# Чтение CSV из S3 (Yandex Object Storage) в `pandas.DataFrame` с запасным

# чтением из локальной копии, если S3 недоступен.

# 

# В `01\\\_read\\\_data.ipynb` реализованы две функции:

# 

# \- `read\\\_s3\\\_csv(bucket, key)` — читает CSV из S3 через `boto3` (`get\\\_object`);

# \- `read\\\_data(bucket, key, local\\\_path=None)` — пробует S3, а при ошибке доступа

# &#x20; или сети (`BotoCoreError`, `ClientError`, `OSError`) выводит предупреждение

# &#x20; и читает локальный CSV. Ошибки формата CSV намеренно не перехватываются.

# 

# \### Источник данных

# 

# | Параметр | Значение |

# |---|---|

# | endpoint\_url | Yandex Object Storage (`https://storage.yandexcloud.net`) |

# | region\_name | `ru-central1` |

# | Bucket | `mlops26-course-bucket` |

# | Key | `prepared/listings.csv` |

# | Локальная копия | `data/listings.csv` (в Git не хранится) |

# 

# \### Доступ к S3

# 

# Ключи в репозиторий не добавляются. Создайте рядом с ноутбуком файл

# `secretkeys.py` (он указан в `.gitignore`):

# 

# ```python

# ACCESS\_KEY = "<SECRET\_ACCESS\_KEY>"

# KEY\_ID = "<ACCESS\_KEY\_ID>"

# ```

# 

# \### Локальная копия данных

# 

# Для запасного сценария положите копию того же CSV в `data/listings.csv`

# (скачайте её один раз из S3 ячейкой «Локальная копия» в ноутбуке или

# получите у преподавателя). Папка `data/` в Git не попадает.


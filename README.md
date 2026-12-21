# Прогнозирование кредитного дефолта

Я работаю МЛ инженером в скоринговом отделе банка, поэтому частично этот проект - мои наработки с банка. Модель оценивает вероятность того, что клиент допустит дефолт по кредитной карте в следующем месяце.

## Что осуществлено:

- датасет UCI Default of Credit Card Clients - [archive.ics.uci.edu/dataset/350/default+of+credit+card+clients?utm_source=chatgpt.com](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients?utm_source=chatgpt.com);
- train, validation и test - 70/15/15;
- Логрег как бейзлайн и CatBoost как кандидат;
- сравнение моделей, MLflow и Quality Gate;
- DVC pipeline: prepare -> evaluate -> validate -> publish;
- Airflow DAG, FastAPI, Docker и CI.

## Запуск

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

DVC описывает воспроизводимые шаги обработки и выпуска. Сырые данные оставлены в `data/raw/` для истории; pipeline читает готовые разбиения.

## Оценка и pipeline

Запускается либо:

```bash
dvc repro
```

Либо по шагам:

```bash
python -m pipeline.prepare
python -m pipeline.evaluate
python -m pipeline.validate
python -m pipeline.publish
```

Шаг `evaluate` обучает baseline и кандидата на train, выбирает модель по ROC-AUC на validation и записывает параметры, метрики и файлы оценки в MLflow. Test используется только для финальной оценки:

```bash
python -m src.credit_risk.final_test
```

Quality Gate требует ROC-AUC не ниже 0.70 и Recall не ниже 0.60 при пороге вероятности 0.35. Порог зафиксирован заранее. Если проверка не проходит, `publish` не выполняется.

## MLflow

Во время оценки MLflow создаёт experiment `credit-default` и два run: `baseline-logistic-regression` и `candidate-catboost`. Параметры, метрики, модель и отчёт сохраняются локально. Интерфейс:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Откройте `http://127.0.0.1:5000`.

## Airflow

DAG `credit_default_pipeline` запускает те же четыре шага. Для локального Airflow установите зависимости командой:

```bash
pip install 'apache-airflow==2.10.5' --constraint 'https://raw.githubusercontent.com/apache/airflow/constraints-2.10.5/constraints-3.12.txt'
export AIRFLOW_HOME="$PWD/.airflow"
airflow standalone
```

DAG находится в `dags/credit_default_pipeline.py. `

## API

Запуск:

```bash
uvicorn app.main:app --reload
```

Маршруты: `GET /health`, `GET /version`, `POST /predict`.

В `POST /predict` передаётся объект `features` со всеми 23 признаками из датасета, кроме ID и целевого столбца. Пример запроса можно получить командой:

```bash
python -m scripts.show_example
```

В ответе вероятность, категория риска, версия модели и `request_id`Docker

```bash
docker build -t credit-risk:local .
docker run --rm -p 8000:8000 credit-risk:local
```

`http://127.0.0.1:8000/health`

## Тесты и CI

```bash
pytest
```

GitHub Actions запускает тесты и проверку Quality Gate без обучения большой модели и без внешнего API.

## Наблюдение и откат

В `artifacts/service_requests.jsonl` сохраняются время, `request_id`, версия, длительность, результат и статус без признаков клиента. `python -m src.credit_risk.monitoring` печатает сводку по задержке и ошибкам.

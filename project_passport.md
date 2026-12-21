## Задача

Оценить вероятность дефолта по кредитной карте в следующем месяце по данным UCI Default of Credit Card Clients.

Классическая ML-модель. Baseline - Logistic Regression, кандидат - CatBoost. Разбиение данных: train 21 000, validation 4 500, test 4 500; random_state=42.

## Исследование данных

В исходных 30 000 строках не найдено пропусков или полных дубликатов; ID уникальны. Доля дефолтов - 22.1%. Для сумм задолженности и платежей отмечены значения за пределами 1.5 IQR, но автоматически они не удалялись. Связи признаков с целевой переменной и границы выбросов рассчитаны только на train.

## Качество

Главные метрики: ROC-AUC и Recall при пороге 0.35. До финального сравнения заданы минимумы ROC-AUC 0.70 и Recall 0.60. Baseline и кандидат оцениваются на одной валидации. Тест используется только для итоговой оценки.

| Модель        | ROC-AUC validation | Recall validation |
| ------------------- | -----------------: | ----------------: |
| Logistic Regression |              0.756 |             0.767 |
| CatBoost            |              0.780 |             0.818 |

Выбран CatBoost, т.к. на тест получились ROC-AUC 0.786, PR-AUC 0.560 и Recall 0.822.

Результаты моделей и примеры ошибок формируются в `artifacts/model_comparison.json` и `artifacts/evaluation_report.md` после `dvc repro`. На 16 eval-случаях отклонены 4 невалидных запроса; среди ошибок прогноза есть false positive `valid-02` и false negative `valid-07`. Выпуск блокируется, если любая граница Quality Gate не пройдена.

## Запуск

Команды установки, pipeline, Airflow, сервиса, Docker и тестов находятся в README. Pipeline состоит из `prepare`, `evaluate`, `validate`, `publish`. При отказе Quality Gate публикуемый артефакт не обновляется. Повторный запуск с теми же входами даёт те же результаты; исходные данные не изменяются. При успешной публикации MLflow может создать новую версию модели.

## Версии и инструменты

- Вариант: Classic ML.
- Python: 3.12.
- Данные: UCI Default of Credit Card Clients, версия v1; хеши сплитов записаны в `artifacts/data_manifest.json`.
- Eval: `eval/eval_cases.jsonl`, версия v1, 16 случаев.
- Baseline run в MLflow: `90b5d6bd1ec74fbcbd1159efb493c316`.
- CatBoost run в MLflow: `9bf0625ab9604ef181ab76571896623a`.
- Выбранная модель: `credit-default-model`, Registry version 3. При повторном успешном запуске Airflow была создана следующая версия — Registry version 4. В сохранённых скриншотах API показана версия 3; версия 4 зафиксирована в artifacts/airflow_run.log
- Версия API-модели: `candidate-catboost-v3`. 
- Airflow DAG: `credit_default_pipeline`. Успешный запуск сохранён в `artifacts/airflow_run.log`.
- Docker tag: `credit-risk:local`.

## Проверка выпуска и сервиса

Quality Gate пропускает модель при ROC-AUC не ниже 0.70 и Recall не ниже 0.60 при пороге 0.35. Пример блокировки версии с низким Recall можно запустить командой `python -m scripts.demo_quality_gate`.

API проверен в Docker: `GET /health`, `GET /version` и `POST /predict` вернули успешные ответы. Скриншоты находятся в `artifacts/screenshots/`.

В лог запроса попадают время, request_id, версия модели, длительность, результат и статус. Признаки клиента не сохраняются. Откат: выбрать нужный Git commit, выполнить `dvc repro`, затем проверить `/health`, `/version` и запрос `/predict`.

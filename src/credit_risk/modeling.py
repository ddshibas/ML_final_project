import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow
import mlflow.catboost
import mlflow.sklearn
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.credit_risk.features import FEATURE_COLUMNS, TARGET, add_features

ROOT = Path(__file__).resolve().parents[2]
THRESHOLD = 0.35


def git_revision():
    try:
        changed = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip()
        if changed:
            return 'uncommitted'
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        return 'unknown'


def build_models():
    baseline = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42))
    candidate = CatBoostClassifier(iterations=250, depth=5, learning_rate=0.05, loss_function='Logloss', auto_class_weights='Balanced', random_seed=42, verbose=False, thread_count=2)
    return {'baseline-logistic-regression': baseline, 'candidate-catboost': candidate}


def calculate_metrics(model, x, y):
    probabilities = model.predict_proba(x)[:, 1]
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        'roc_auc': float(roc_auc_score(y, probabilities)),
        'pr_auc': float(average_precision_score(y, probabilities)),
        'recall': float(recall_score(y, predictions, zero_division=0)),
        'precision': float(precision_score(y, predictions, zero_division=0)),
        'f1': float(f1_score(y, predictions, zero_division=0)),
        'threshold': THRESHOLD,
    }


def evaluate_models():
    train = pd.read_csv(ROOT / 'data/splits/train.csv')
    validation = pd.read_csv(ROOT / 'data/splits/validation.csv')
    x_train = add_features(train[FEATURE_COLUMNS])
    y_train = train[TARGET]
    x_validation = add_features(validation[FEATURE_COLUMNS])
    y_validation = validation[TARGET]
    os.environ.setdefault('MLFLOW_TRACKING_URI', 'sqlite:///mlflow.db')
    mlflow.set_tracking_uri(os.environ['MLFLOW_TRACKING_URI'])
    mlflow.set_experiment('credit-default')
    revision = git_revision()
    results = {}
    selected_name = None
    selected_score = -1
    selected_model = None
    for name, model in build_models().items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(x_train, y_train)
            metrics = calculate_metrics(model, x_validation, y_validation)
            params = {'model': name, 'features': 'v1', 'eval_version': 'v1', 'threshold': THRESHOLD, 'random_state': 42, 'python_version': sys.version.split()[0], 'pandas_version': version('pandas'), 'sklearn_version': version('scikit-learn')}
            if name == 'candidate-catboost':
                params.update({'model_library_version': version('catboost'), 'iterations': 250, 'depth': 5, 'learning_rate': 0.05, 'auto_class_weights': 'Balanced'})
            else:
                params.update({'model_library_version': version('scikit-learn'), 'C': 0.1, 'class_weight': 'balanced', 'max_iter': 1000})
            mlflow.log_params(params)
            mlflow.set_tags({'git_revision': revision, 'data_version': 'credit-default-v1', 'eval_version': 'v1'})
            mlflow.log_metrics(metrics)
            mlflow.log_dict(metrics, 'validation_metrics.json')
            if name == 'candidate-catboost':
                model_info = mlflow.catboost.log_model(model, artifact_path='model')
            else:
                model_info = mlflow.sklearn.log_model(model, artifact_path='model')
            results[name] = {'run_id': run.info.run_id, **metrics}
            results[name]['model_uri'] = model_info.model_uri
            score = metrics['roc_auc']
            if score > selected_score:
                selected_name, selected_score, selected_model = name, score, model
    model_dir = ROOT / 'artifacts/models'
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({'name': selected_name, 'model': selected_model}, model_dir / 'candidate.joblib')
    registered = mlflow.register_model(results[selected_name]['model_uri'], 'credit-default-model')
    results[selected_name]['registry_version'] = registered.version
    selected = results[selected_name]
    suite = evaluate_case_file(selected_model)
    result = {'selected_model': selected_name, 'git_revision': revision, 'metrics': results, 'eval_suite': suite, 'quality_gate': {'min_roc_auc': 0.70, 'min_recall': 0.60, 'threshold': THRESHOLD}}
    (ROOT / 'artifacts/model_comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    write_report(result)
    return result


def write_report(result):
    lines = ['# Результаты сравнения моделей', '', f"Выбрана модель: `{result['selected_model']}`.", '', '| Модель | ROC-AUC | PR-AUC | Recall | Precision | F1 |', '|---|---:|---:|---:|---:|---:|']
    for name, values in result['metrics'].items():
        lines.append(f"| {name} | {values['roc_auc']:.3f} | {values['pr_auc']:.3f} | {values['recall']:.3f} | {values['precision']:.3f} | {values['f1']:.3f} |")
    lines.extend(['', 'Порог вероятности: 0.35. Метрики рассчитаны на validation. Test в этом сравнении не использовался.', '', '## Небольшой eval-набор', '', f"Проверено случаев: {result['eval_suite']['cases']}; ошибочных прогнозов: {len(result['eval_suite']['errors'])}; некорректных запросов отклонено: {result['eval_suite']['invalid_rejected']}.", ''])
    for error in result['eval_suite']['errors'][:2]:
        lines.append(f"- `{error['id']}`: ожидался класс {error['expected_label']}, получен {error['predicted_label']} (вероятность {error['probability']:.3f}).")
    if not result['eval_suite']['errors']:
        lines.append('- На eval-наборе ошибок классификации не найдено.')
    lines.append('')
    (ROOT / 'artifacts/evaluation_report.md').write_text('\n'.join(lines), encoding='utf-8')


def evaluate_case_file(model):
    cases = [json.loads(line) for line in (ROOT / 'eval/eval_cases.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    errors = []
    valid_count = 0
    invalid_rejected = 0
    for case in cases:
        features = case['input'].get('features', {})
        valid = set(features) == set(FEATURE_COLUMNS) and all(isinstance(value, (int, float)) for value in features.values())
        if not case['expected_valid']:
            invalid_rejected += int(not valid)
            continue
        if not valid:
            errors.append({'id': case['id'], 'expected_label': case['expected_label'], 'predicted_label': -1, 'probability': 0.0})
            continue
        probability = float(model.predict_proba(add_features(pd.DataFrame([features])))[0, 1])
        predicted = int(probability >= THRESHOLD)
        valid_count += 1
        if predicted != case['expected_label']:
            errors.append({'id': case['id'], 'expected_label': case['expected_label'], 'predicted_label': predicted, 'probability': probability})
    return {'cases': len(cases), 'valid_cases': valid_count, 'invalid_rejected': invalid_rejected, 'errors': errors}


def load_model(path=None):
    model_path = Path(path or ROOT / 'release/current/model.joblib')
    return joblib.load(model_path)


def predict_probability(bundle, features):
    row = pd.DataFrame([features]).loc[:, FEATURE_COLUMNS]
    row = add_features(row)
    return float(bundle['model'].predict_proba(row)[0, 1])

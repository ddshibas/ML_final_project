import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score

from src.credit_risk.features import FEATURE_COLUMNS, TARGET, add_features
from src.credit_risk.modeling import THRESHOLD, load_model

ROOT = Path(__file__).resolve().parents[2]


def main():
    data = pd.read_csv(ROOT / 'data/splits/test.csv')
    bundle = load_model()
    features = add_features(data[FEATURE_COLUMNS])
    probabilities = bundle['model'].predict_proba(features)[:, 1]
    labels = data[TARGET]
    result = {'model': bundle['name'], 'rows': len(data), 'roc_auc': float(roc_auc_score(labels, probabilities)), 'pr_auc': float(average_precision_score(labels, probabilities)), 'recall': float(recall_score(labels, probabilities >= THRESHOLD)), 'threshold': THRESHOLD}
    (ROOT / 'artifacts/final_test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f"Модель: {result['model']}")
    print(f"ROC-AUC: {result['roc_auc']:.3f}")
    print(f"PR-AUC: {result['pr_auc']:.3f}")
    print(f"Recall при пороге {THRESHOLD}: {result['recall']:.3f}")


if __name__ == '__main__':
    main()

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_metrics(metrics):
    return metrics['roc_auc'] >= 0.70 and metrics['recall'] >= 0.60


def main():
    result = json.loads((ROOT / 'artifacts/model_comparison.json').read_text(encoding='utf-8'))
    selected = result['metrics'][result['selected_model']]
    passed = check_metrics(selected)
    gate = {'passed': passed, 'model': result['selected_model'], 'metrics': selected, 'limits': {'roc_auc': 0.70, 'recall': 0.60}}
    (ROOT / 'artifacts/quality_gate.json').write_text(json.dumps(gate, indent=2), encoding='utf-8')
    (ROOT / 'artifacts/quality_gate.md').write_text(f"# Проверка выпуска\n\nСтатус: {'разрешён' if passed else 'заблокирован'}.\n\nМодель: `{result['selected_model']}`. ROC-AUC: {selected['roc_auc']:.3f}. Recall: {selected['recall']:.3f}.\n", encoding='utf-8')
    if not passed:
        raise SystemExit('Quality Gate заблокировал выпуск')


if __name__ == '__main__':
    main()

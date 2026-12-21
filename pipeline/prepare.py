import hashlib
import json
from pathlib import Path

import pandas as pd

from src.credit_risk.features import FEATURE_COLUMNS, TARGET
from src.credit_risk.eda import run_eda

ROOT = Path(__file__).resolve().parents[1]


def main():
    run_eda()
    result = {'version': 'v1', 'splits': {}}
    for name in ['train', 'validation', 'test']:
        path = ROOT / f'data/splits/{name}.csv'
        data = pd.read_csv(path)
        if TARGET not in data or any(column not in data for column in FEATURE_COLUMNS):
            raise ValueError(f'Некорректные столбцы в {path}')
        if data.isna().any().any():
            raise ValueError(f'В {path} есть пропуски')
        result['splits'][name] = {'rows': len(data), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    output = ROOT / 'artifacts/data_manifest.json'
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

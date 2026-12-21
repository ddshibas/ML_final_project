import json
from pathlib import Path

import pandas as pd

from src.credit_risk.features import FEATURE_COLUMNS

root = Path(__file__).resolve().parents[1]
row = pd.read_csv(root / 'data/splits/validation.csv').iloc[0]
print(json.dumps({'features': {name: float(row[name]) for name in FEATURE_COLUMNS}}, indent=2))

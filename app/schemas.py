from math import isfinite

from pydantic import BaseModel, ConfigDict, field_validator

from src.credit_risk.features import FEATURE_COLUMNS


class PredictionRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={'example': {'features': {
        'LIMIT_BAL': 20000,
        'SEX': 2,
        'EDUCATION': 2,
        'MARRIAGE': 1,
        'AGE': 24,
        'PAY_0': 2,
        'PAY_2': 2,
        'PAY_3': -1,
        'PAY_4': -1,
        'PAY_5': -2,
        'PAY_6': -2,
        'BILL_AMT1': 3913,
        'BILL_AMT2': 3102,
        'BILL_AMT3': 689,
        'BILL_AMT4': 0,
        'BILL_AMT5': 0,
        'BILL_AMT6': 0,
        'PAY_AMT1': 0,
        'PAY_AMT2': 689,
        'PAY_AMT3': 0,
        'PAY_AMT4': 0,
        'PAY_AMT5': 0,
        'PAY_AMT6': 0
    }}})
    features: dict[str, float]

    @field_validator('features')
    @classmethod
    def check_features(cls, values):
        missing = set(FEATURE_COLUMNS) - set(values)
        extra = set(values) - set(FEATURE_COLUMNS)
        if missing or extra:
            raise ValueError(f'Проверьте признаки: пропущены {sorted(missing)}, лишние {sorted(extra)}')
        if len(values) > 30 or any(not isfinite(value) for value in values.values()):
            raise ValueError('Значения должны быть конечными числами')
        return values


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    default_probability: float
    risk_category: str

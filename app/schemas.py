from math import isfinite

from pydantic import BaseModel, field_validator

from src.credit_risk.features import FEATURE_COLUMNS


class PredictionRequest(BaseModel):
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

from app.main import create_app
from app.schemas import PredictionRequest
from src.credit_risk.features import FEATURE_COLUMNS


class FakePredictor:
    def predict(self, features):
        return 0.42

    def version(self):
        return 'test-v1'


def get_routes(app):
    return {route.path: route.endpoint for route in app.routes if hasattr(route, 'endpoint')}


def test_health_and_version():
    routes = get_routes(create_app(FakePredictor()))
    assert routes['/health']() == {'status': 'ok'}
    assert routes['/version']() == {'model_version': 'test-v1'}


def test_prediction(monkeypatch, tmp_path):
    monkeypatch.setenv('REQUEST_LOG', str(tmp_path / 'requests.jsonl'))
    routes = get_routes(create_app(FakePredictor()))
    features = {name: 1 for name in FEATURE_COLUMNS}
    response = routes['/predict'](PredictionRequest(features=features))
    assert response.risk_category == 'высокий'
    assert response.model_version == 'test-v1'
    assert response.request_id


def test_invalid_request_is_rejected():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PredictionRequest(features={'AGE': 35})


def test_openapi_has_complete_prediction_example():
    schema = create_app(FakePredictor()).openapi()
    example = schema['components']['schemas']['PredictionRequest']['example']['features']
    assert set(example) == set(FEATURE_COLUMNS)

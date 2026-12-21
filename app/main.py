import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, HTTPException

from app.schemas import PredictionRequest, PredictionResponse
from src.credit_risk.modeling import load_model, predict_probability


class Predictor:
    def __init__(self):
        self.path = os.getenv('MODEL_PATH', 'release/current/model.joblib')
        self.model = None

    def get_model(self):
        if self.model is None:
            if not Path(self.path).exists():
                raise FileNotFoundError(self.path)
            self.model = load_model(self.path)
        return self.model

    def predict(self, features):
        return predict_probability(self.get_model(), features)

    def version(self):
        path = Path(self.path).with_name('version.json')
        if path.exists():
            return json.loads(path.read_text(encoding='utf-8')).get('version', 'local')
        return os.getenv('MODEL_VERSION', 'local')


def create_app(predictor=None):
    app = FastAPI(title='Прогноз кредитного дефолта', version='1.0')
    app.state.predictor = predictor or Predictor()

    @app.get('/health')
    def health():
        return {'status': 'ok'}

    @app.get('/version')
    def version():
        return {'model_version': app.state.predictor.version()}

    @app.post('/predict', response_model=PredictionResponse)
    def predict(request: PredictionRequest):
        request_id = str(uuid4())
        started = time.perf_counter()
        predictor = app.state.predictor
        try:
            probability = predictor.predict(request.features)
            if probability < 0.10:
                category = 'низкий'
            elif probability <= 0.30:
                category = 'средний'
            else:
                category = 'высокий'
            result = PredictionResponse(request_id=request_id, model_version=predictor.version(), default_probability=probability, risk_category=category)
            status = 'ok'
            return result
        except FileNotFoundError as error:
            status = 'model_missing'
            raise HTTPException(status_code=503, detail='Модель ещё не опубликована') from error
        except Exception as error:
            status = 'error'
            raise HTTPException(status_code=500, detail='Не удалось выполнить прогноз') from error
        finally:
            log_path = Path(os.getenv('REQUEST_LOG', 'artifacts/service_requests.jsonl'))
            log_path.parent.mkdir(parents=True, exist_ok=True)
            entry = {'timestamp': datetime.now(timezone.utc).isoformat(), 'request_id': request_id, 'model_version': predictor.version(), 'duration_ms': round((time.perf_counter() - started) * 1000, 2), 'status': locals().get('status', 'error')}
            if 'probability' in locals():
                entry['default_probability'] = round(probability, 6)
                entry['risk_category'] = category
            with log_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(entry) + '\n')

    return app


app = create_app()

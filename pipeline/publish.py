import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    gate = json.loads((ROOT / 'artifacts/quality_gate.json').read_text(encoding='utf-8'))
    if not gate['passed']:
        raise SystemExit('Нельзя публиковать модель: Quality Gate не пройден')
    release = ROOT / 'release/current'
    release.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / 'artifacts/models/candidate.joblib', release / 'model.joblib')
    info = {'version': f"{gate['model']}-v{gate['metrics'].get('registry_version', 'local')}", 'model': gate['model'], 'registry_version': gate['metrics'].get('registry_version'), 'metrics': gate['metrics']}
    (release / 'version.json').write_text(json.dumps(info, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

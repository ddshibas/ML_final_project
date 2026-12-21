import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    path = ROOT / 'artifacts/service_requests.jsonl'
    if not path.exists():
        print('Запросов пока нет')
        return
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    durations = [row['duration_ms'] for row in rows]
    errors = sum(row['status'] != 'ok' for row in rows)
    print(f'Запросов: {len(rows)}')
    print(f'Ошибок: {errors}')
    print(f"Среднее время: {sum(durations) / len(durations):.1f} мс")
    print(f'Максимальное время: {max(durations):.1f} мс')


if __name__ == '__main__':
    main()

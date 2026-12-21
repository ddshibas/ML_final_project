import json
import os
from pathlib import Path
from tempfile import gettempdir

os.environ.setdefault('MPLCONFIGDIR', str(Path(gettempdir()) / 'credit-risk-matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TARGET = 'default payment next month'


def run_eda():
    raw_path = ROOT / 'data/raw/default of credit card clients.xls'
    raw = pd.read_excel(raw_path, header=1)
    train = pd.read_csv(ROOT / 'data/splits/train.csv')
    splits = {name: pd.read_csv(ROOT / f'data/splits/{name}.csv') for name in ['train', 'validation', 'test']}
    counts = raw[TARGET].value_counts().sort_index().to_dict()
    missing = raw.isna().sum().to_dict()
    duplicates = int(raw.duplicated().sum())
    duplicate_ids = int(raw['ID'].duplicated().sum())
    invalid_targets = sorted(set(raw[TARGET].dropna()) - {0, 1})
    outliers = {}
    money_columns = ['LIMIT_BAL', *[f'BILL_AMT{i}' for i in range(1, 7)], *[f'PAY_AMT{i}' for i in range(1, 7)]]
    for column in money_columns:
        low = train[column].quantile(0.25)
        high = train[column].quantile(0.75)
        spread = high - low
        count = int(((train[column] < low - 1.5 * spread) | (train[column] > high + 1.5 * spread)).sum())
        outliers[column] = {'count': count, 'share': round(count / len(train), 4)}
    correlations = train.corr(numeric_only=True)[TARGET].drop(TARGET).abs().sort_values(ascending=False).head(8)
    split_summary = {name: {'rows': len(data), 'default_rate': round(float(data[TARGET].mean()), 4)} for name, data in splits.items()}
    summary = {
        'dataset': 'Default of Credit Card Clients',
        'rows': len(raw),
        'columns': len(raw.columns),
        'target': TARGET,
        'target_counts': {str(key): int(value) for key, value in counts.items()},
        'default_rate': round(float(raw[TARGET].mean()), 4),
        'missing_values': {key: int(value) for key, value in missing.items() if value},
        'missing_values_total': int(raw.isna().sum().sum()),
        'duplicate_rows': duplicates,
        'duplicate_ids': duplicate_ids,
        'invalid_target_values': [int(value) for value in invalid_targets],
        'categorical_codes': {column: sorted(int(value) for value in raw[column].dropna().unique()) for column in ['SEX', 'EDUCATION', 'MARRIAGE']},
        'train_outliers_iqr': outliers,
        'train_target_correlations': {key: round(float(value), 4) for key, value in correlations.items()},
        'splits': split_summary,
        'eda_scope': 'Доли классов и структура проверены на исходном наборе. Описательная статистика, выбросы и связи с целевым классом рассчитаны только на train.'
    }
    out_dir = ROOT / 'artifacts'
    out_dir.mkdir(exist_ok=True)
    (out_dir / 'eda_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    write_report(summary)
    make_plots(train, summary)
    if summary['missing_values_total'] or duplicates or duplicate_ids or invalid_targets:
        raise ValueError('Проверка данных не пройдена: см. artifacts/eda_report.md')
    return summary


def write_report(summary):
    lines = [
        '# Исследование данных',
        '',
        '## Данные и задача',
        '',
        f"В файле {summary['rows']:,} строк и {summary['columns']} столбцов. Цель — `default payment next month`. Класс 1 означает дефолт в следующем месяце.",
        '',
        f"Класс 0: {summary['target_counts']['0']:,}; класс 1: {summary['target_counts']['1']:,}. Доля дефолтов: {summary['default_rate']:.1%}.",
        '',
        '## Проверки качества',
        '',
        f"Пропусков: {summary['missing_values_total']}. Полных повторов строк: {summary['duplicate_rows']}. Повторов ID: {summary['duplicate_ids']}. Некорректных меток цели: {len(summary['invalid_target_values'])}.",
        '',
        'Пропусков нет, ID уникальны, метка цели содержит только 0 и 1.',
        '',
        '### Кодировки категорий',
        '',
        f"- SEX: {summary['categorical_codes']['SEX']}.",
        f"- EDUCATION: {summary['categorical_codes']['EDUCATION']}; значения 0, 5 и 6 оставлены как отдельные исходные коды.",
        f"- MARRIAGE: {summary['categorical_codes']['MARRIAGE']}; значение 0 оставлено как отдельный исходный код.",
        '',
        '### Числовые признаки',
        '',
        'Денежные признаки имеют разные масштабы и длинные хвосты. В таблице показана доля значений за пределами 1.5 IQR, границы рассчитаны только по train.',
        '',
        '| Признак | Доля за пределами 1.5 IQR |',
        '|---|---:|'
    ]
    for column, values in summary['train_outliers_iqr'].items():
        lines.append(f"| {column} | {values['share']:.1%} |")
    lines.extend(['', '## Разбиение данных', '', '| Часть | Строк | Доля дефолтов |', '|---|---:|---:|'])
    for name, values in summary['splits'].items():
        lines.append(f"| {name} | {values['rows']:,} | {values['default_rate']:.1%} |")
    lines.extend(['', 'Разбиение стратифицированное: доли классов близки. Масштабирование и обучение моделей выполняются отдельно на train. Test не использовался для выбора признаков и параметров.', '', '## Связь признаков с целью', '', 'На train по абсолютной корреляции выделяются:'])
    lines.extend([f"- {name}: {value:.3f}." for name, value in summary['train_target_correlations'].items()])
    lines.extend(['', 'Корреляция не доказывает причинную связь и не заменяет оценку модели.', '', '## Графики', '', '- `eda_target.png` — баланс целевого класса.', '- `eda_distributions.png` — возраст и кредитный лимит.', '- `eda_correlations.png` — признаки с наибольшей абсолютной корреляцией с целью.', '', '## Выводы', '', 'Классы несбалансированы, поэтому Accuracy не подходит как единственная метрика. При сравнении моделей используем ROC-AUC, PR-AUC и Recall. Значения EDUCATION и MARRIAGE не объединяются без отдельного обоснования.', ''])
    (ROOT / 'artifacts/eda_report.md').write_text('\n'.join(lines), encoding='utf-8')


def make_plots(train, summary):
    out_dir = ROOT / 'artifacts'
    counts = train[TARGET].value_counts().sort_index()
    figure, axis = plt.subplots(figsize=(5, 3))
    axis.bar(['Без дефолта', 'Дефолт'], [counts.get(0, 0), counts.get(1, 0)], color=['#6a9f91', '#d98272'])
    axis.set_title('Целевой класс в train')
    axis.set_ylabel('Клиенты')
    figure.tight_layout()
    figure.savefig(out_dir / 'eda_target.png', dpi=140)
    plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3))
    axes[0].hist(train['AGE'], bins=20, color='#6a9f91')
    axes[0].set_title('Возраст')
    axes[1].hist(train['LIMIT_BAL'], bins=25, color='#53799a')
    axes[1].set_title('Кредитный лимит')
    figure.tight_layout()
    figure.savefig(out_dir / 'eda_distributions.png', dpi=140)
    plt.close(figure)
    correlations = pd.Series(summary['train_target_correlations']).sort_values()
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.barh(correlations.index, correlations.values, color='#53799a')
    axis.set_title('Связь признаков с дефолтом на train')
    axis.set_xlabel('Абсолютная корреляция')
    figure.tight_layout()
    figure.savefig(out_dir / 'eda_correlations.png', dpi=140)
    plt.close(figure)

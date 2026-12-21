import pandas as pd

TARGET = 'default payment next month'
PAY_COLUMNS = ['PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6']
FEATURE_COLUMNS = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    *PAY_COLUMNS,
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]


def add_features(data):
    result = data.copy()
    bill_columns = [f'BILL_AMT{i}' for i in range(1, 7)]
    amount_columns = [f'PAY_AMT{i}' for i in range(1, 7)]
    result['AVG_BILL'] = result[bill_columns].mean(axis=1)
    result['AVG_PAY'] = result[amount_columns].mean(axis=1)
    result['UTILIZATION'] = result['AVG_BILL'] / result['LIMIT_BAL'].replace(0, 1)
    result['DELAY_COUNT'] = (result[PAY_COLUMNS] > 0).sum(axis=1)
    result['MAX_DELAY'] = result[PAY_COLUMNS].clip(lower=0).max(axis=1)
    result['BILL_TREND'] = result['BILL_AMT1'] - result['BILL_AMT6']
    return result

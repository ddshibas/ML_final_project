import pandas as pd

from src.credit_risk.features import add_features


def test_feature_engineering_adds_expected_columns():
    row = {f'BILL_AMT{i}': 100 * i for i in range(1, 7)}
    row.update({f'PAY_AMT{i}': 10 * i for i in range(1, 7)})
    row.update({f'PAY_{i}': 1 if i < 4 else 0 for i in [0, 2, 3, 4, 5, 6]})
    row['LIMIT_BAL'] = 1000
    result = add_features(pd.DataFrame([row]))
    assert {'AVG_BILL', 'AVG_PAY', 'UTILIZATION', 'DELAY_COUNT', 'MAX_DELAY', 'BILL_TREND'} <= set(result.columns)
    assert result.loc[0, 'DELAY_COUNT'] == 3

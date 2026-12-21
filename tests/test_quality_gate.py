from pipeline.validate import check_metrics


def test_quality_gate_allows_candidate():
    assert check_metrics({'roc_auc': 0.75, 'recall': 0.65})


def test_quality_gate_blocks_low_recall():
    assert not check_metrics({'roc_auc': 0.75, 'recall': 0.59})


def test_quality_gate_blocks_low_auc():
    assert not check_metrics({'roc_auc': 0.69, 'recall': 0.70})

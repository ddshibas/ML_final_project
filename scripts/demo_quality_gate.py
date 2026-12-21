from pipeline.validate import check_metrics

allowed = {'roc_auc': 0.75, 'recall': 0.65}
blocked = {'roc_auc': 0.75, 'recall': 0.55}
print(f"Хорошая версия: {'разрешена' if check_metrics(allowed) else 'заблокирована'}")
print(f"Версия с низким Recall: {'разрешена' if check_metrics(blocked) else 'заблокирована'}")

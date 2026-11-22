"""Binary discrimination metrics."""


def auroc(labels: list[int], scores: list[float]) -> float:
    """Return ROC AUC for positive label 1 and negative label 0."""
    from sklearn.metrics import roc_auc_score

    if set(labels) != {0, 1}:
        raise ValueError("AUROC requires both binary classes")
    return float(roc_auc_score(labels, scores))

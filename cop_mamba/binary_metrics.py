"""Video-level binary metrics for LMVD. A tie at 0.5 is negative."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)


def metrics(labels, probabilities, threshold=0.5):
    y, p = np.asarray(labels), np.asarray(probabilities)
    if len(y) == 0 or not np.isfinite(p).all():
        raise ValueError("Empty or nonfinite predictions")
    pred = p > threshold
    both = len(np.unique(y)) == 2
    result = dict(
        n=len(y),
        threshold=threshold,
        accuracy=float(accuracy_score(y, pred)),
        precision=float(precision_score(y, pred, zero_division=0)),
        recall=float(recall_score(y, pred, zero_division=0)),
        f1=float(f1_score(y, pred, zero_division=0)),
        macro_f1=float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
        balanced_accuracy=float(balanced_accuracy_score(y, pred)) if both else None,
        auroc=float(roc_auc_score(y, p)) if both else None,
        auprc=float(average_precision_score(y, p)) if both else None,
        confusion_matrix=confusion_matrix(y, pred, labels=[0, 1]).tolist(),
    )

    result["avg"] = sum(result[k] for k in ("accuracy", "precision", "recall", "f1")) / 4.0
    return result

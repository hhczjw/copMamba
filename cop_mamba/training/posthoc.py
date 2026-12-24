"""E8: fit a positive scalar on validation scores from the retrained headless model."""

import numpy as np

from ..metrics import eval_regression


def _split(rows, name):
    if not rows:
        raise ValueError(f"Empty {name} split")
    ids = [r["id"] for r in rows]
    if any(not isinstance(k, str) or not k.strip() for k in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"Missing or duplicate {name} clip ID")
    scores = np.asarray([r["prediction"] for r in rows], dtype=np.float64)
    labels = np.asarray([r["label"] for r in rows], dtype=np.float64)
    for values in (scores, labels):
        if values.ndim != 1 or not np.isfinite(values).all():
            raise ValueError(f"Expected finite scalar predictions and labels in {name}")
    return set(ids), scores, labels


def _fit_gain(scores, labels):
    # |y - c*s| = |s| * |y/s - c|. Zero scores contribute a constant.
    keep = scores != 0
    if not keep.any():
        raise ValueError("All validation scores are zero, so the gain is unidentified")
    ratios = labels[keep] / scores[keep]
    order = np.argsort(ratios, kind="stable")
    cumulative = np.cumsum(np.abs(scores[keep])[order])
    half = cumulative[-1] / 2
    # Table 3 uses the lower weighted median. If the interval of minimizers
    # straddles zero, only the upper endpoint is a positive median endpoint.
    gain = ratios[order[np.searchsorted(cumulative, half)]]
    if gain <= 0:
        gain = ratios[order[np.searchsorted(cumulative, half, side="right")]]
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Validation MAE has no finite positive minimizing gain")
    return float(gain)


def fit_and_score(valid_rows, test_rows):
    """Return E8 metrics and adjusted test rows for one frozen checkpoint.

    Both inputs are the rows from engine.evaluate. Only the validation split
    determines the gain. Predictions are unclipped for MAE and correlation.
    """
    valid_ids, scores, labels = _split(valid_rows, "validation")
    test_ids, test_scores, test_labels = _split(test_rows, "test")
    if not valid_ids.isdisjoint(test_ids):
        raise ValueError("Overlapping validation and test clip IDs")
    gain = _fit_gain(scores, labels)
    adjusted = gain * test_scores
    if not np.isfinite(adjusted).all():
        raise ValueError("Non-finite adjusted test predictions")
    report = dict(
        gain=gain,
        valid_count=len(scores),
        valid_nonzero_scores=int(np.count_nonzero(scores)),
        test_count=len(test_scores),
        valid_mae=float(np.mean(np.abs(gain * scores - labels))),
        raw_metrics=eval_regression(test_scores, test_labels),
        metrics=eval_regression(adjusted, test_labels),
    )
    adjusted_rows = [
        dict(row, raw_prediction=row["prediction"], prediction=float(value))
        for row, value in zip(test_rows, adjusted, strict=True)
    ]
    return report, adjusted_rows

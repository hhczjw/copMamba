"""MOSI regression metrics, with both zero-label conventions."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def _multiclass_acc(preds: np.ndarray, truths: np.ndarray) -> float:
    return float(np.sum(np.round(preds) == np.round(truths))) / float(len(truths))


def eval_regression(preds: np.ndarray, truths: np.ndarray) -> Dict[str, float]:
    """
    MOSEI / MOSI 标准指标.
    preds, truths: (N,) float
    """
    preds = np.asarray(preds).reshape(-1)
    truths = np.asarray(truths).reshape(-1)

    mae = float(np.mean(np.abs(preds - truths)))
    # 审查4 修复: 早期 epoch / 退化模型 preds 或 truths 方差为 0 时 corrcoef → NaN
    if len(preds) > 1:
        # 任一序列方差≈0 直接报 0 (相关无意义)
        p_std = float(np.std(preds))
        t_std = float(np.std(truths))
        if p_std < 1e-8 or t_std < 1e-8:
            corr = 0.0
        else:
            c = np.corrcoef(preds, truths)[0, 1]
            corr = float(c) if np.isfinite(c) else 0.0
    else:
        corr = 0.0

    # Acc-7: [-3,3] 离散
    preds_a7 = np.clip(preds, a_min=-3.0, a_max=3.0)
    truths_a7 = np.clip(truths, a_min=-3.0, a_max=3.0)
    acc7 = _multiclass_acc(preds_a7, truths_a7)

    # Acc-5
    preds_a5 = np.clip(preds, a_min=-2.0, a_max=2.0)
    truths_a5 = np.clip(truths, a_min=-2.0, a_max=2.0)
    acc5 = _multiclass_acc(preds_a5, truths_a5)

    # Non0 excludes true zeros and uses a strict positive decision.
    non_zeros = truths != 0
    if non_zeros.any():
        bp = (preds[non_zeros] > 0).astype(int)
        bt = (truths[non_zeros] > 0).astype(int)
        acc2_non0 = float(accuracy_score(bt, bp))
        f1_non0 = float(f1_score(bt, bp, average="weighted"))
    else:
        acc2_non0, f1_non0 = 0.0, 0.0

    # Has0 includes all clips. A zero score belongs to the nonnegative class.
    bp_h = (preds >= 0).astype(int)
    bt_h = (truths >= 0).astype(int)
    acc2_has0 = float(accuracy_score(bt_h, bp_h))
    f1_has0 = float(f1_score(bt_h, bp_h, average="weighted"))

    return {
        "MAE": mae,
        "Corr": corr,
        # Keep the original keys for checkpoint selection and existing clients.
        "Acc2": acc2_non0,
        "F1": f1_non0,
        "Acc2_non0": acc2_non0,
        "F1_non0": f1_non0,
        "Acc2_has0": acc2_has0,
        "F1_has0": f1_has0,
        "Acc5": acc5,
        "Acc7": acc7,
    }

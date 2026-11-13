"""Detection metrics used across the project.

EER (equal error rate): the threshold where "real called fake" and "fake called real" are
equally frequent; the standard number in voice anti-spoofing (lower is better).
AUC: probability a random fake scores higher than a random real (higher is better).
Both ignore the real/fake ratio, unlike accuracy, so splits with different ratios compare fairly.
"""
from __future__ import annotations

import numpy as np


def eer(labels, scores) -> float:
    from sklearn.metrics import roc_curve
    labels, scores = np.asarray(labels), np.asarray(scores)
    if len(np.unique(labels)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def auc(labels, scores) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    return float(roc_auc_score(labels, scores))


def summary(labels, scores) -> dict:
    return {"n": int(len(labels)), "eer": eer(labels, scores), "auc": auc(labels, scores)}

"""Metrics (proposal §9, PRD FR-5). All computed on tgt_test only."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

EPS = 1e-7


def _clip(p):
    return np.clip(np.asarray(p, dtype=np.float64), EPS, 1 - EPS)


def auroc(y, p) -> float:
    return float(roc_auc_score(y, p))


def logloss(y, p) -> float:
    p = _clip(p)
    y = np.asarray(y)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p) -> float:
    return float(np.mean((np.asarray(p, dtype=np.float64) - np.asarray(y)) ** 2))


def ece(y, p, n_bins: int = 15) -> float:
    """Expected calibration error with equal-width bins on P(y=1)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y)
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def accuracy(y, p, threshold: float = 0.5) -> float:
    return float(np.mean((np.asarray(p) >= threshold).astype(int) == np.asarray(y)))


METRICS = {"auroc": auroc, "logloss": logloss, "brier": brier, "ece": ece, "acc": accuracy}


def all_metrics(y, p) -> dict[str, float]:
    return {name: fn(y, p) for name, fn in METRICS.items()}

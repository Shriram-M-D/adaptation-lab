"""Estimands and statistics (proposal §6, §9, §10; PRD FR-7).

Pre-registered choices:
- For each (pair, arm, k) the metric is averaged over draws; TB/AG are computed from those means.
- TB is computed within one family: TB = A_pool - max(A_src, A_tgt(k)).
- Unit of analysis = target state. A target state appearing under several sources is averaged
  across sources for the primary test; per-source results are also reported.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr, wilcoxon

FAMILY_ARMS = {
    "tabpfn": {"src": "T1", "tgt": "T2", "pool": ["T3", "T4", "T5"]},
    "lgb": {"src": "G1", "tgt": "G2", "pool": ["G3", "G4", "G5"]},
}
ARM_FAMILY = {a: fam for fam, d in FAMILY_ARMS.items() for a in [d["src"], d["tgt"], *d["pool"]]}


def transfer_benefit(a_pool, a_src, a_tgt):
    return np.asarray(a_pool) - np.maximum(np.asarray(a_src), np.asarray(a_tgt))


def adaptation_gain(a_pool, a_src):
    return np.asarray(a_pool) - np.asarray(a_src)


def bootstrap_ci(values, stat=np.median, n: int = 10_000, seed: int = 0, level: float = 0.95):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    stats = np.apply_along_axis(stat, 1, values[idx])
    lo, hi = np.percentile(stats, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(lo), float(hi)


def bootstrap_spearman_ci(x, y, n: int = 10_000, seed: int = 0, level: float = 0.95):
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) == 0 or np.ptp(y[i]) == 0:
            continue
        rhos.append(spearmanr(x[i], y[i]).statistic)
    lo, hi = np.percentile(rhos, [(1 - level) / 2 * 100, (1 + level) / 2 * 100])
    return float(spearmanr(x, y).statistic), float(lo), float(hi)


def wilcoxon_paired(a, b, alternative: str = "two-sided") -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    if np.allclose(d, 0):
        return 1.0
    return float(wilcoxon(d, alternative=alternative, zero_method="wilcox").pvalue)


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni step-down adjusted p-values. Input/Output: {key: p}."""
    keys = sorted(pvals, key=lambda k: pvals[k])
    m = len(keys)
    adj, running = {}, 0.0
    for i, k in enumerate(keys):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def sign_counts(values, tol: float = 0.0) -> dict:
    v = np.asarray(values, float)
    return {"n": int(len(v)), "n_pos": int((v > tol).sum()), "n_neg": int((v < -tol).sum())}

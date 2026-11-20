"""EM label-shift (prior) correction, Saerens, Latinne & Decaestecker (2002). Binary case.

Needs only UNLABELED target features. For binary classification the correction is a monotone
transform of p, so AUROC is unchanged (sanity S1).
"""
from __future__ import annotations

import numpy as np


def reweight(p_src: np.ndarray, pi_src: float, pi_t: float) -> np.ndarray:
    num = p_src * (pi_t / pi_src)
    den = num + (1 - p_src) * ((1 - pi_t) / (1 - pi_src))
    return num / den


def em_prior_correction(p_src, pi_src: float, max_iter: int = 1000, tol: float = 1e-8):
    """p_src: source-model P(y=1|x) on unlabeled target rows; pi_src: source P(y=1).

    Returns (corrected probabilities, estimated target prior).
    """
    p_src = np.clip(np.asarray(p_src, dtype=np.float64), 1e-12, 1 - 1e-12)
    pi_t = float(pi_src)
    p_t = p_src
    for _ in range(max_iter):
        p_t = reweight(p_src, pi_src, pi_t)
        new_pi = float(p_t.mean())
        if abs(new_pi - pi_t) < tol:
            pi_t = new_pi
            break
        pi_t = new_pi
    return reweight(p_src, pi_src, pi_t), pi_t

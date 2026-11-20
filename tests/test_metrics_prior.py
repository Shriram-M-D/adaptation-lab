"""Unit tests: metrics vs sklearn, EM prior correction (incl. sanity S1), TB arithmetic."""
import numpy as np
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.metrics import accuracy, all_metrics, auroc, brier, ece, logloss
from src.prior import em_prior_correction, reweight

rng = np.random.default_rng(0)
Y = (rng.random(2000) < 0.3).astype(int)
P = np.clip(0.3 + 0.4 * (Y - 0.3) + rng.normal(0, 0.2, 2000), 0.01, 0.99)


def test_metrics_match_sklearn():
    assert np.isclose(auroc(Y, P), roc_auc_score(Y, P))
    assert np.isclose(logloss(Y, P), log_loss(Y, P))
    assert np.isclose(brier(Y, P), brier_score_loss(Y, P))
    assert np.isclose(accuracy(Y, P), np.mean((P >= 0.5) == Y))


def test_ece_perfectly_calibrated_is_small():
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    assert ece(y, p) < 0.01
    assert ece(y, np.full_like(p, 0.99)) > 0.4


def test_all_metrics_keys():
    assert set(all_metrics(Y, P)) == {"auroc", "logloss", "brier", "ece", "acc"}


def test_reweight_identity_when_priors_equal():
    assert np.allclose(reweight(P, 0.3, 0.3), P)


def test_em_auroc_invariant_S1():
    p_t, _ = em_prior_correction(P, pi_src=0.5)
    assert abs(roc_auc_score(Y, P) - roc_auc_score(Y, p_t)) < 1e-12


def test_em_recovers_shifted_prior():
    # simulate a calibrated source model with pi_s = 0.5, deploy where pi_t = 0.2
    n = 50_000
    y = (rng.random(n) < 0.2).astype(int)
    score = rng.normal(loc=np.where(y == 1, 1.0, -1.0), scale=1.0)
    p_src = 1 / (1 + np.exp(-2 * score))  # exact posterior under equal priors
    p_t, pi_t = em_prior_correction(p_src, pi_src=0.5)
    assert abs(pi_t - 0.2) < 0.02
    assert logloss(y, p_t) < logloss(y, p_src)

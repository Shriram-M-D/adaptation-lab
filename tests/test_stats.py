import numpy as np

from src.stats import (adaptation_gain, bootstrap_ci, bootstrap_spearman_ci, holm, sign_counts,
                       transfer_benefit, wilcoxon_paired)


def test_tb_and_ag():
    assert np.isclose(transfer_benefit(0.80, 0.78, 0.75), 0.02)
    assert np.isclose(transfer_benefit(0.80, 0.78, 0.82), -0.02)
    assert np.isclose(adaptation_gain(0.80, 0.78), 0.02)


def test_bootstrap_ci_brackets_median():
    v = np.random.default_rng(1).normal(0.01, 0.005, 30)
    lo, hi = bootstrap_ci(v, n=2000)
    assert lo < np.median(v) < hi and lo > 0


def test_holm_monotone_and_known_values():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)


def test_wilcoxon_detects_shift_and_zero():
    rng = np.random.default_rng(2)
    a = rng.normal(0, 1, 25)
    assert wilcoxon_paired(a + 1, a) < 0.001
    assert wilcoxon_paired(a, a) == 1.0


def test_spearman_ci():
    x = np.arange(20.0)
    rho, lo, hi = bootstrap_spearman_ci(x, x + np.random.default_rng(3).normal(0, 2, 20), n=500)
    assert rho > 0.8 and lo > 0.4


def test_sign_counts():
    assert sign_counts([0.1, -0.2, 0.0, 0.3]) == {"n": 4, "n_pos": 2, "n_neg": 1}

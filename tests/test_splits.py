"""Sanity S4 (disjointness) and S5 (stratified k-draws) on synthetic data."""
import numpy as np
import pytest

from src.config import load_config
from src.splits import assert_disjoint, draw_k, split_source, split_target

CFG = load_config()


@pytest.mark.parametrize("n", [5000, 7300, 40000])
def test_target_split_disjoint_and_sized(n):
    t = split_target(n, CFG, f"X{n}")
    assert len(t.test) == CFG["tgt_test"] and len(t.filter) == CFG["tgt_filter"]
    assert CFG["tgt_pool_min"] <= len(t.pool) <= CFG["tgt_pool_max"]
    assert len(t.oracle) <= CFG["tgt_oracle_max"]
    assert_disjoint({"a": t.pool, "b": t.filter, "c": t.test, "d": t.oracle})


def test_source_split_disjoint():
    s = split_source(100_000, CFG, "CA")
    assert len(s.train) == CFG["n_src_train"] and len(s.val) == CFG["n_src_val"]
    assert_disjoint({"a": s.train, "b": s.val, "c": s.heldout})


def test_splits_deterministic():
    a, b = split_target(9000, CFG, "OH"), split_target(9000, CFG, "OH")
    assert np.array_equal(a.test, b.test) and np.array_equal(a.pool, b.pool)


def test_overlap_detected():
    with pytest.raises(AssertionError):
        assert_disjoint({"a": np.array([1, 2]), "b": np.array([2, 3])})


@pytest.mark.parametrize("k", [32, 128, 512])
@pytest.mark.parametrize("pos_rate", [0.05, 0.35, 0.9])
def test_draw_k_stratified(k, pos_rate):
    rng = np.random.default_rng(0)
    y = (rng.random(3000) < pos_rate).astype(int)
    pool = np.arange(3000)
    for seed in range(5):
        idx = draw_k(pool, y, k, seed)
        assert len(idx) == k and len(np.unique(idx)) == k
        assert set(np.unique(y[idx])) == {0, 1}
        assert y[idx].sum() >= 2 and (1 - y[idx]).sum() >= 2


def test_negative_control_label_is_not_a_state():
    """Regression: the control was once labelled "NC", which is North Carolina."""
    from src.data import ALL_STATES
    from src.grid import NEG_CONTROL
    assert NEG_CONTROL not in ALL_STATES

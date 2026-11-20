"""Sanity checks S1-S6 (proposal §11, PRD FR-8). Run as pytest: `python run.py sanity`.

All must pass before the main grid; on success run.py writes results/sanity_passed.json
stamped with the config hash, and the grid refuses to start without it.
Uses the first drawn target of each source (3 real pairs).
"""
import numpy as np
import pandas as pd
import pytest

from src import arms_lgb as G
from src import arms_tabpfn as T
from src.config import RESULTS_DIR, load_config
from src.data import state_sizes
from src.grid import NEG_CONTROL, SourceBundle, run_k_cell, target_data
from src.metrics import auroc
from src.pairs import draw_targets
from src.prior import em_prior_correction
from src.splits import assert_disjoint, draw_k
from src.stats import transfer_benefit

CFG = load_config()


@pytest.fixture(scope="module")
def pairs():
    path = RESULTS_DIR / "pairs_drawn.csv"
    df = pd.read_csv(path) if path.exists() else draw_targets(state_sizes(), CFG)
    return [(s, df[df.source == s].target.iloc[0]) for s in CFG["sources"]]


@pytest.fixture(scope="module")
def bundles():
    return {s: SourceBundle(s, CFG) for s in CFG["sources"]}


def test_S1_prior_correction_preserves_auroc(pairs, bundles):
    for s, t in pairs:
        X, y, _, ts = target_data(bundles[s], t, CFG)
        p = G.arm_G1(bundles[s].g1, X[ts.test])
        pc, _ = em_prior_correction(p, bundles[s].pi_src)
        assert abs(auroc(y[ts.test], p) - auroc(y[ts.test], pc)) < 1e-12


def test_S2_negative_control(bundles):
    """Pseudo-target = held-out source rows: no gap, and no transfer effect in any arm."""
    s = CFG["sources"][0]
    b = bundles[s]
    X, y, _, ts = target_data(b, NEG_CONTROL, CFG)
    gap = auroc(b.yv, G.arm_G1(b.g1, b.Xv)) - auroc(y[ts.test], G.arm_G1(b.g1, X[ts.test]))
    assert abs(gap) < 0.02, f"NC gap {gap:.4f}"
    rows = pd.DataFrame(run_k_cell(b, NEG_CONTROL, 128, 0, CFG))
    a = rows[rows.metric == "auroc"].set_index("arm").value
    a_src_g = auroc(y[ts.test], G.arm_G1(b.g1, X[ts.test]))
    a_src_t = auroc(y[ts.test], T.predict(b.Xs, b.ys, X[ts.test], CFG))
    # A spurious *positive* TB on same-distribution data would signal leakage or an arm bug.
    # A small negative TB is allowed: up-weighting k noisy rows (G3/G4) can genuinely cost a bit.
    for arm in ["G3", "G4", "G5"]:
        tb = float(transfer_benefit(a[arm], a_src_g, a["G2"]))
        assert -0.03 < tb < 0.01, f"NC TB {arm} = {tb:.4f}"
    for arm in ["T3", "T4", "T5"]:
        tb = float(transfer_benefit(a[arm], a_src_t, a["T2"]))
        assert -0.03 < tb < 0.01, f"NC TB {arm} = {tb:.4f}"


def test_S3_in_distribution_auroc_plausible(bundles):
    """Folktables ACSIncome in-distribution AUROC is typically ~0.85-0.90 for strong models."""
    for s, b in bundles.items():
        g = auroc(b.yv, G.arm_G1(b.g1, b.Xv))
        assert 0.80 < g < 0.93, f"{s} G1 src_val AUROC {g:.3f}"
    b = bundles[CFG["sources"][0]]
    t = auroc(b.yv, T.predict(b.Xs, b.ys, b.Xv, CFG))
    assert 0.80 < t < 0.93, f"T1 src_val AUROC {t:.3f}"


def test_S4_real_splits_disjoint(pairs, bundles):
    for s, t in pairs:
        b = bundles[s]
        assert_disjoint({"train": b.split.train, "val": b.split.val, "heldout": b.split.heldout})
        _, _, _, ts = target_data(b, t, CFG)
        assert_disjoint({"pool": ts.pool, "filter": ts.filter, "test": ts.test,
                         "oracle": ts.oracle})


def test_S5_kdraws_have_both_classes(pairs, bundles):
    for s, t in pairs:
        _, y, _, ts = target_data(bundles[s], t, CFG)
        for k in CFG["k_values"]:
            for d in range(CFG["n_draws"]):
                idx = draw_k(ts.pool, y, k, d)
                assert set(np.unique(y[idx])) == {0, 1}


def test_S6_reproducible(pairs, bundles):
    s, t = pairs[0]
    a = pd.DataFrame(run_k_cell(bundles[s], t, 32, 0, CFG))
    b = pd.DataFrame(run_k_cell(bundles[s], t, 32, 0, CFG))
    assert np.allclose(a.value.to_numpy(), b.value.to_numpy(), atol=1e-6)


def report(path=RESULTS_DIR / "sanity_report.json"):
    """Record the numbers behind S1-S3 (the tests above only assert bounds)."""
    import json

    bundles = {s: SourceBundle(s, CFG) for s in CFG["sources"]}
    drawn = pd.read_csv(RESULTS_DIR / "pairs_drawn.csv")
    out = {"S1_max_auroc_change": 0.0, "S3_src_val_auroc": {}, "S2_negative_control": {}}
    for s, b in bundles.items():
        t = drawn[drawn.source == s].target.iloc[0]
        X, y, _, ts = target_data(b, t, CFG)
        p = G.arm_G1(b.g1, X[ts.test])
        pc, _ = em_prior_correction(p, b.pi_src)
        out["S1_max_auroc_change"] = max(out["S1_max_auroc_change"],
                                         abs(auroc(y[ts.test], p) - auroc(y[ts.test], pc)))
        out["S3_src_val_auroc"][s] = {"G1": auroc(b.yv, G.arm_G1(b.g1, b.Xv))}
    b = bundles[CFG["sources"][0]]
    out["S3_src_val_auroc"][b.state]["T1"] = auroc(b.yv, T.predict(b.Xs, b.ys, b.Xv, CFG))
    X, y, _, ts = target_data(b, NEG_CONTROL, CFG)
    out["S2_negative_control"]["gap_G1"] = (auroc(b.yv, G.arm_G1(b.g1, b.Xv))
                                            - auroc(y[ts.test], G.arm_G1(b.g1, X[ts.test])))
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

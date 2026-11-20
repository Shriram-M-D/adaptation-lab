"""LightGBM arms G1-G5 (proposal §8.2, PRD FR-4) and the one-time parameter freeze.

Every arm is a pure function of (source rows, k target rows, test X) -> P(y=1).
Parameters are frozen once on CA src_val and never touch target data.
"""
from __future__ import annotations

import itertools
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from .config import ROOT, RESULTS_DIR, load_config

warnings.filterwarnings("ignore", message=".*X does not have valid feature names.*")


def add_flag(X: np.ndarray, flag: int) -> np.ndarray:
    return np.hstack([X, np.full((len(X), 1), flag, dtype=X.dtype)])


def _params(cfg):
    return dict(cfg["lgb_params"])


def _fit(X, y, cfg, sample_weight=None, seed=0, **overrides):
    params = {**_params(cfg), "random_state": seed, **overrides}
    m = lgb.LGBMClassifier(**params)
    m.fit(X, y, sample_weight=sample_weight)
    return m


def fit_G1(Xs, ys, cfg):
    """Source-only model (also the init model for G5)."""
    return _fit(Xs, ys, cfg)


def arm_G1(model, Xt):
    return model.predict_proba(Xt)[:, 1]


def arm_G2(Xk, yk, Xt, cfg, seed=0):
    """Target-only: train on the k target rows. min_child_samples is capped so tiny k can split."""
    mcs = min(cfg["lgb_params"].get("min_child_samples", 20), max(1, len(yk) // 10))
    m = _fit(Xk, yk, cfg, seed=seed, min_child_samples=mcs)
    return m.predict_proba(Xt)[:, 1]


def balanced_weights(n_src: int, k: int) -> np.ndarray:
    """Each target row weight = N_src / k, so both domains carry equal total weight."""
    return np.concatenate([np.ones(n_src), np.full(k, n_src / k)])


def arm_G3(Xs, ys, Xk, yk, Xt, cfg, seed=0):
    w = balanced_weights(len(ys), len(yk))
    m = _fit(np.vstack([Xs, Xk]), np.concatenate([ys, yk]), cfg, sample_weight=w, seed=seed)
    return m.predict_proba(Xt)[:, 1]


def arm_G4(Xs, ys, Xk, yk, Xt, cfg, seed=0):
    """G3 + is_target feature (EasyAdapt-lite). Test rows are target -> flag 1."""
    w = balanced_weights(len(ys), len(yk))
    X = np.vstack([add_flag(Xs, 0), add_flag(Xk, 1)])
    m = _fit(X, np.concatenate([ys, yk]), cfg, sample_weight=w, seed=seed)
    return m.predict_proba(add_flag(Xt, 1))[:, 1]


def arm_G5(g1_model, Xk, yk, Xt, cfg, seed=0):
    """Continue boosting the source model on the k target rows (fixed extra rounds)."""
    mcs = min(cfg["lgb_params"].get("min_child_samples", 20), max(1, len(yk) // 10))
    params = {**_params(cfg), "n_estimators": cfg["g5_extra_rounds"], "random_state": seed,
              "min_child_samples": mcs}
    m = lgb.LGBMClassifier(**params)
    m.fit(Xk, yk, init_model=g1_model.booster_)
    return m.predict_proba(Xt)[:, 1]


def fit_oracle(Xo, yo, cfg):
    return _fit(Xo, yo, cfg)


def freeze_lgb_params(cfg: dict | None = None) -> dict:
    """Small grid over num_leaves x learning_rate on CA src_val only (never target data).

    Writes the winner into config.yaml and the full grid to results/lgb_tuning.csv.
    """
    from sklearn.metrics import roc_auc_score

    from .data import load_state
    from .splits import split_source

    cfg = cfg or load_config()
    X, y, _ = load_state("CA")
    s = split_source(len(y), cfg, "CA")
    rows = []
    for nl, lr in itertools.product([15, 31, 63], [0.03, 0.05, 0.1]):
        m = _fit(X[s.train], y[s.train], cfg, num_leaves=nl, learning_rate=lr)
        auc = roc_auc_score(y[s.val], m.predict_proba(X[s.val])[:, 1])
        rows.append({"num_leaves": nl, "learning_rate": lr, "src_val_auroc": auc})
        print(rows[-1], flush=True)
    grid = pd.DataFrame(rows).sort_values("src_val_auroc", ascending=False)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    grid.to_csv(RESULTS_DIR / "lgb_tuning.csv", index=False)
    best = grid.iloc[0]

    path = ROOT / "config.yaml"
    text = path.read_text(encoding="utf-8")
    cfg_new = yaml.safe_load(text)
    old_nl, old_lr = cfg_new["lgb_params"]["num_leaves"], cfg_new["lgb_params"]["learning_rate"]
    text = text.replace(f"num_leaves: {old_nl}", f"num_leaves: {int(best.num_leaves)}", 1)
    text = text.replace(f"learning_rate: {old_lr}", f"learning_rate: {best.learning_rate}", 1)
    path.write_text(text, encoding="utf-8")
    print(f"frozen: num_leaves={int(best.num_leaves)} learning_rate={best.learning_rate} "
          f"(src_val AUROC {best.src_val_auroc:.4f})")
    return {"num_leaves": int(best.num_leaves), "learning_rate": float(best.learning_rate)}

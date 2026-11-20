"""Resumable experiment grid (PRD FR-6).

Stage A ("k0" cells, one per drawn pair + one negative-control pseudo-pair per source):
  T1/G1 source-only on src_val, tgt_filter and tgt_test; P0 prior correction; target oracle.
  The pair gap filter is applied from tgt_filter numbers only.
Stage B ("k" cells, one per kept pair x k x draw): arms T2-T5 and G2-G5.

Every cell writes one shard (results/shards/<cell>.parquet). A shard's existence = cell done,
so a crash/restart resumes without duplicates. Shards are merged into results/results.parquet.
"""
from __future__ import annotations

import json
import time
import traceback

import numpy as np
import pandas as pd

from . import arms_lgb as G
from . import arms_tabpfn as T
from .config import RESULTS_DIR, config_hash, load_config
from .data import ALL_STATES, load_state, state_sizes
from .metrics import all_metrics, auroc
from .pairs import apply_gap_filter, draw_targets
from .prior import em_prior_correction
from .splits import split_source, split_target, stable_seed

SHARDS = RESULTS_DIR / "shards"
PREDS = RESULTS_DIR / "preds"
N_PRED_SAMPLE = 300
# Label for the negative-control pseudo-target. Must not be a state code ("NC" is North Carolina).
NEG_CONTROL = "NEGCTRL"


# ---------------------------------------------------------------- data access
class SourceBundle:
    """Source split + fitted source-only models (shared across all targets of that source)."""

    def __init__(self, state: str, cfg: dict):
        self.state = state
        X, y, rid = load_state(state)
        self.X, self.y, self.rid = X, y, rid
        self.split = split_source(len(y), cfg, state)
        tr = self.split.train
        self.Xs, self.ys = X[tr], y[tr]
        self.Xs5, self.ys5 = self.Xs[: cfg["n_src_t5"]], self.ys[: cfg["n_src_t5"]]
        self.Xv, self.yv = X[self.split.val], y[self.split.val]
        self.pi_src = float(self.ys.mean())
        self._g1 = None
        self.cfg = cfg

    @property
    def g1(self):
        if self._g1 is None:
            self._g1 = G.fit_G1(self.Xs, self.ys, self.cfg)
        return self._g1


def target_data(source: SourceBundle, target: str, cfg: dict):
    """Return (X, y, row_id, TargetSplit). Target NEG_CONTROL = held-out source rows (negative control)."""
    if target == NEG_CONTROL:
        h = source.split.heldout
        X, y, rid = source.X[h], source.y[h], source.rid[h]
        return X, y, rid, split_target(len(y), cfg, f"NC-{source.state}")
    X, y, rid = load_state(target)
    return X, y, rid, split_target(len(y), cfg, target)


def k_seed(cfg, source, target, k, draw):
    return stable_seed(cfg["seed"], "k", source, target, k, draw)


# ---------------------------------------------------------------- cells
def _rows(base: dict, arm: str, split: str, metrics: dict, seconds: float | None = None):
    return [{**base, "arm": arm, "split": split, "metric": m, "value": v, "seconds": seconds}
            for m, v in metrics.items()]


def run_k0_cell(src: SourceBundle, target: str, cfg: dict) -> list[dict]:
    X, y, _, ts = target_data(src, target, cfg)
    base = {"source": src.state, "target": target, "is_nc": target == NEG_CONTROL, "k": 0, "draw": -1}
    rows: list[dict] = []
    preds = {}

    # T1: one TabPFN pass over src_val + tgt_filter + tgt_test
    Xq = np.vstack([src.Xv, X[ts.filter], X[ts.test]])
    t0 = time.perf_counter()
    p = T.predict(src.Xs, src.ys, Xq, cfg)
    sec = time.perf_counter() - t0
    nv, nf = len(src.yv), len(ts.filter)
    pv, pf, pt = p[:nv], p[nv:nv + nf], p[nv + nf:]
    rows += _rows(base, "T1", "src_val", {"auroc": auroc(src.yv, pv)}, sec)
    rows += _rows(base, "T1", "tgt_filter", {"auroc": auroc(y[ts.filter], pf)}, sec)
    rows += _rows(base, "T1", "tgt_test", all_metrics(y[ts.test], pt), sec)
    preds["T1"] = pt

    # G1
    t0 = time.perf_counter()
    g1 = src.g1
    gv, gf, gt = (G.arm_G1(g1, a) for a in (src.Xv, X[ts.filter], X[ts.test]))
    sec = time.perf_counter() - t0
    rows += _rows(base, "G1", "src_val", {"auroc": auroc(src.yv, gv)}, sec)
    rows += _rows(base, "G1", "tgt_filter", {"auroc": auroc(y[ts.filter], gf)}, sec)
    rows += _rows(base, "G1", "tgt_test", all_metrics(y[ts.test], gt), sec)
    preds["G1"] = gt

    # P0: EM prior correction from UNLABELED tgt_test features
    yt = y[ts.test]
    for arm, ps in (("T1", pt), ("G1", gt)):
        pc, pi_est = em_prior_correction(ps, src.pi_src)
        m = all_metrics(yt, pc)
        m["pi_est"] = pi_est
        m["auroc_diff_vs_uncorrected"] = abs(m["auroc"] - auroc(yt, ps))
        rows += _rows(base, f"P0-{arm}", "tgt_test", m)
        preds[f"P0-{arm}"] = pc

    # oracle (target-only, trained on tgt_oracle): context only, how much room there was
    if len(ts.oracle) >= 500:
        t0 = time.perf_counter()
        po = T.predict(X[ts.oracle], y[ts.oracle], X[ts.test], cfg)
        rows += _rows(base, "T-oracle", "tgt_test", all_metrics(yt, po), time.perf_counter() - t0)
        go = G.fit_oracle(X[ts.oracle], y[ts.oracle], cfg).predict_proba(X[ts.test])[:, 1]
        rows += _rows(base, "G-oracle", "tgt_test", all_metrics(yt, go))

    rows += _rows(base, "META", "tgt_test", {
        "pi_src": src.pi_src, "pi_tgt": float(yt.mean()),
        "n_target_rows": float(len(y)), "n_pool": float(len(ts.pool)),
        "n_oracle": float(len(ts.oracle))})
    _save_preds(src.state, target, 0, yt, preds)
    return rows


def run_k_cell(src: SourceBundle, target: str, k: int, draw: int, cfg: dict) -> list[dict]:
    from .splits import draw_k

    X, y, _, ts = target_data(src, target, cfg)
    kidx = draw_k(ts.pool, y, k, k_seed(cfg, src.state, target, k, draw))
    Xk, yk = X[kidx], y[kidx]
    Xt, yt = X[ts.test], y[ts.test]
    base = {"source": src.state, "target": target, "is_nc": target == NEG_CONTROL, "k": k, "draw": draw}
    arms = {
        "T2": lambda: T.predict(Xk, yk, Xt, cfg),
        "T3": lambda: T.predict(np.vstack([src.Xs, Xk]), np.concatenate([src.ys, yk]), Xt, cfg),
        "T4": lambda: T.predict(np.vstack([G.add_flag(src.Xs, 0), G.add_flag(Xk, 1)]),
                                np.concatenate([src.ys, yk]), G.add_flag(Xt, 1), cfg),
        "T5": lambda: T.predict(np.vstack([src.Xs5, Xk]), np.concatenate([src.ys5, yk]), Xt, cfg),
        "G2": lambda: G.arm_G2(Xk, yk, Xt, cfg, seed=draw),
        "G3": lambda: G.arm_G3(src.Xs, src.ys, Xk, yk, Xt, cfg, seed=draw),
        "G4": lambda: G.arm_G4(src.Xs, src.ys, Xk, yk, Xt, cfg, seed=draw),
        "G5": lambda: G.arm_G5(src.g1, Xk, yk, Xt, cfg, seed=draw),
    }
    rows, preds = [], {}
    for arm, fn in arms.items():
        t0 = time.perf_counter()
        p = fn()
        rows += _rows(base, arm, "tgt_test", all_metrics(yt, p), time.perf_counter() - t0)
        preds[arm] = p
    if draw == 0:
        _save_preds(src.state, target, k, yt, preds)
    return rows


def _save_preds(source, target, k, y, preds: dict):
    """Keep a fixed 300-row sample of test predictions for the demo app."""
    PREDS.mkdir(parents=True, exist_ok=True)
    idx = np.random.default_rng(0).choice(len(y), min(N_PRED_SAMPLE, len(y)), replace=False)
    np.savez_compressed(PREDS / f"{source}_{target}_k{k}.npz", y=y[idx],
                        **{a: np.asarray(p)[idx].astype(np.float32) for a, p in preds.items()})


# ---------------------------------------------------------------- orchestration
def _shard(cell_id: str):
    return SHARDS / f"{cell_id}.parquet"


def _run_cell(cell_id: str, fn, chash: str, log) -> bool:
    if _shard(cell_id).exists():
        return True
    t0 = time.perf_counter()
    try:
        rows = fn()
    except Exception:  # keep going; failed cells are re-run on the next invocation
        log(f"FAILED {cell_id}\n{traceback.format_exc()}")
        return False
    df = pd.DataFrame(rows)
    df["config_hash"] = chash
    SHARDS.mkdir(parents=True, exist_ok=True)
    tmp = _shard(cell_id).with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(_shard(cell_id))
    log(f"done {cell_id} in {time.perf_counter() - t0:.1f}s")
    return True


def merge_shards() -> pd.DataFrame:
    files = sorted(SHARDS.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(RESULTS_DIR / "results.parquet", index=False)
    return df


def compute_gaps(df: pd.DataFrame) -> pd.DataFrame:
    a = df[(df.k == 0) & (df.metric == "auroc") & df.arm.isin(["T1", "G1"])
           & df.split.isin(["src_val", "tgt_filter"]) & (~df.is_nc)]
    w = a.pivot_table(index=["source", "target"], columns=["arm", "split"], values="value")
    out = pd.DataFrame({
        "gap_tabpfn": w[("T1", "src_val")] - w[("T1", "tgt_filter")],
        "gap_lgb": w[("G1", "src_val")] - w[("G1", "tgt_filter")],
    }).reset_index()
    return out


def run_grid(only: list[str] | None = None, cfg: dict | None = None):
    """only: optional list of source states to run (lets teammates/machines split the grid)."""
    cfg = cfg or load_config()
    assert NEG_CONTROL not in ALL_STATES, "negative-control label collides with a state code"
    chash = config_hash(cfg)
    stamp = RESULTS_DIR / "sanity_passed.json"
    if not stamp.exists() or json.loads(stamp.read_text())["config_hash"] != chash:
        raise SystemExit("Sanity gate not passed for this config. Run `python run.py sanity` first.")

    log_path = RESULTS_DIR / "grid.log"

    def log(msg):
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    drawn_path = RESULTS_DIR / "pairs_drawn.csv"
    pairs = pd.read_csv(drawn_path) if drawn_path.exists() else draw_targets(state_sizes(), cfg)
    sources = only or cfg["sources"]
    bundles = {s: SourceBundle(s, cfg) for s in sources}

    # Stage A
    for s in sources:
        for t in [*pairs[pairs.source == s].target, NEG_CONTROL]:
            _run_cell(f"{s}_{t}_k0", lambda s=s, t=t: run_k0_cell(bundles[s], t, cfg), chash, log)

    df = merge_shards()
    gaps = compute_gaps(df)
    if set(gaps.source) >= set(cfg["sources"]):  # filter only once every source has stage-A rows
        filt, delta = apply_gap_filter(gaps, cfg)
        filt.to_csv(RESULTS_DIR / "pairs.csv", index=False)
        log(f"pair filter: delta={delta}, kept {int(filt.kept.sum())}/{len(filt)}")
    else:
        filt = apply_gap_filter(gaps, cfg)[0]
        log("warning: not all sources have stage-A results; filter computed on a subset")
    kept = filt[filt.kept & filt.source.isin(sources)]

    # Stage B (NC pseudo-pairs always run)
    cells = [(r.source, r.target) for r in kept.itertuples()] + [(s, NEG_CONTROL) for s in sources]
    total = len(cells) * len(cfg["k_values"]) * cfg["n_draws"]
    done = 0
    for s, t in cells:
        for k in cfg["k_values"]:
            for d in range(cfg["n_draws"]):
                _run_cell(f"{s}_{t}_k{k}_d{d}",
                          lambda s=s, t=t, k=k, d=d: run_k_cell(bundles[s], t, k, d, cfg), chash, log)
                done += 1
                if done % 25 == 0:
                    log(f"progress {done}/{total}")
    df = merge_shards()
    log(f"grid complete: {len(df)} rows")
    return df

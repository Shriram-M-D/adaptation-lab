"""Shift-pair construction (proposal §7.3) and the pre-registered gap filter (§7.5).

Targets are a seeded random draw (never chosen by looking at results). The draw happens before
any model is run and is written to results/pairs_drawn.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RESULTS_DIR, load_config
from .splits import stable_seed


def draw_targets(sizes: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    eligible = sizes[(sizes.n_rows >= cfg["min_target_rows"])
                     & (~sizes.state.isin(cfg["exclude_states"]))].state.tolist()
    eligible = sorted(eligible)
    rows = []
    for src in cfg["sources"]:
        rng = np.random.default_rng(stable_seed(cfg["seed"], "targets", src))
        cands = [s for s in eligible if s != src]
        chosen = rng.choice(cands, cfg["n_targets_per_source"], replace=False)
        for order, tgt in enumerate(chosen):
            rows.append({"source": src, "target": str(tgt), "draw_order": order})
    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS_DIR / "pairs_drawn.csv", index=False)
    return df


def apply_gap_filter(gaps: pd.DataFrame, cfg: dict | None = None) -> tuple[pd.DataFrame, float]:
    """gaps: one row per (source, target) with columns gap_tabpfn, gap_lgb.

    Keep a pair if the source-only gap is >= delta for at least one family. If fewer than
    min_pairs survive, use the pre-registered fallback delta (reported as a deviation).
    """
    cfg = cfg or load_config()
    delta = cfg["delta"]
    keep = (gaps[["gap_tabpfn", "gap_lgb"]].max(axis=1) >= delta)
    if keep.sum() < cfg["min_pairs"]:
        delta = cfg["delta_fallback"]
        keep = (gaps[["gap_tabpfn", "gap_lgb"]].max(axis=1) >= delta)
    out = gaps.assign(kept=keep.values, delta_used=delta)
    return out, delta

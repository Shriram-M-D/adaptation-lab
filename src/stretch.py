"""Phase 6 stretch analyses (run only after the main grid; PRD §3.2, proposal §8.3 #1 and §7.2).

1. G1-full: LightGBM source-only trained on ALL source rows except src_val and the held-out
   negative-control rows' test split ("what a practitioner would do"). Checks whether the
   pilot-driven N_src = 4,000 cap changes the picture.
2. G1-cat: LightGBM source-only (N_src = 4,000) with native categorical handling for
   COW/MAR/OCCP/POBP/RELP/RAC1P instead of ordinal codes (encoding sensitivity).

Both are k = 0 (no target labels), evaluated on the same tgt_test rows as the main grid, for all
30 drawn pairs. Output: results/stretch_source_only.csv. These rows are NOT part of H1-H4.
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import RESULTS_DIR, load_config
from .data import CATEGORICAL, FEATURES, load_state
from .grid import SourceBundle, target_data
from .metrics import all_metrics


def run_stretch(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    drawn = pd.read_csv(RESULTS_DIR / "pairs_drawn.csv")
    cat_idx = [FEATURES.index(c) for c in CATEGORICAL]
    rows = []
    for s in cfg["sources"]:
        b = SourceBundle(s, cfg)
        X, y, _ = load_state(s)
        # all rows except src_val; held-out NC rows are fine to train on here (NC isn't evaluated)
        full = np.setdiff1d(np.arange(len(y)), b.split.val)
        t0 = time.perf_counter()
        g_full = lgb.LGBMClassifier(**cfg["lgb_params"], random_state=0).fit(X[full], y[full])
        t_full = time.perf_counter() - t0
        g_cat = lgb.LGBMClassifier(**cfg["lgb_params"], random_state=0).fit(
            b.Xs, b.ys, categorical_feature=cat_idx)
        for name, m in (("G1-full", g_full), ("G1-cat", g_cat)):
            rows.append({"source": s, "target": "src_val", "arm": name,
                         **all_metrics(b.yv, m.predict_proba(b.Xv)[:, 1])})
        rows.append({"source": s, "target": "src_val", "arm": "G1",
                     **all_metrics(b.yv, b.g1.predict_proba(b.Xv)[:, 1])})
        for t in drawn[drawn.source == s].target:
            Xt_all, yt_all, _, ts = target_data(b, t, cfg)
            Xt, yt = Xt_all[ts.test], yt_all[ts.test]
            for name, m in (("G1-full", g_full), ("G1-cat", g_cat), ("G1", b.g1)):
                rows.append({"source": s, "target": t, "arm": name,
                             **all_metrics(yt, m.predict_proba(Xt)[:, 1])})
        print(f"{s}: G1-full trained on {len(full):,} rows in {t_full:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "stretch_source_only.csv", index=False)
    return df


if __name__ == "__main__":
    run_stretch()

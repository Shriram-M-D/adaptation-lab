"""Phase 6 stretch summaries (not part of the pre-registered H1-H4; reported as exploratory).

- Source-size sensitivity: G1-full (all source rows) vs G1 (4,000 rows), and vs the best k-shot
  arm per family, on the filter-kept pairs.
- Encoding sensitivity: G1-cat (native categoricals) vs G1 (ordinal codes).
- H4 sensitivity: Spearman rho on kept pairs only, and per pair rather than per target state.
Output: results/tables/stretch.json and stretch_source_only_summary.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.frames import arm_means, load_pairs, load_results
from src.config import RESULTS_DIR, load_config
from src.stats import bootstrap_ci, bootstrap_spearman_ci

OUT = RESULTS_DIR / "tables"


def main():
    cfg = load_config()
    st = pd.read_csv(RESULTS_DIR / "stretch_source_only.csv")
    pairs = load_pairs()
    kept = pairs[pairs.kept][["source", "target"]]
    out = {}

    w = st[st.target != "src_val"].pivot_table(index=["source", "target"], columns="arm",
                                               values="auroc").reset_index()
    w["full_minus_4k"] = w["G1-full"] - w["G1"]
    w["cat_minus_ordinal"] = w["G1-cat"] - w["G1"]
    wk = w.merge(kept, on=["source", "target"])

    # best k-shot pooled arm per family vs full-source LightGBM (kept pairs, per target state)
    am = arm_means(load_results())
    am = am.merge(kept, on=["source", "target"])
    for fam, arms in (("tabpfn", ["T3", "T4", "T5"]), ("lgb", ["G3", "G4", "G5"])):
        for k in cfg["k_values"]:
            best = am[am.arm.isin(arms) & (am.k == k)].groupby(["source", "target"]).value.max()
            d = (best.rename("best_pool").reset_index().merge(wk, on=["source", "target"]))
            d["best_pool_minus_full"] = d.best_pool - d["G1-full"]
            v = d.groupby("target").best_pool_minus_full.mean().to_numpy()
            lo, hi = bootstrap_ci(v, n=cfg["n_bootstrap"])
            out[f"best_{fam}_pool_minus_G1full_k{k}"] = {
                "median": float(np.median(v)), "ci": [lo, hi],
                "n_pos": int((v > 0).sum()), "n": int(len(v))}

    for col in ["full_minus_4k", "cat_minus_ordinal"]:
        v = wk.groupby("target")[col].mean().to_numpy()
        lo, hi = bootstrap_ci(v, n=cfg["n_bootstrap"])
        out[col] = {"median": float(np.median(v)), "ci": [lo, hi],
                    "n_pos": int((v > 0).sum()), "n": int(len(v))}
    sv = st[st.target == "src_val"].pivot_table(index="source", columns="arm", values="auroc")
    out["src_val_auroc"] = sv.round(4).to_dict(orient="index")

    # H4 sensitivity
    ls = pd.read_csv(OUT / "label_shift.csv")
    h4 = {}
    for fam, g in ls.groupby("family"):
        gk = g.merge(kept, on=["source", "target"])
        stk = gk.groupby("target", as_index=False)[["abs_dpi", "logloss_reduction"]].mean()
        rho, lo, hi = bootstrap_spearman_ci(stk.abs_dpi, stk.logloss_reduction, n=cfg["n_bootstrap"])
        rho_p, lo_p, hi_p = bootstrap_spearman_ci(g.abs_dpi, g.logloss_reduction, n=cfg["n_bootstrap"])
        h4[fam] = {"kept_pairs_by_state": {"rho": rho, "ci": [lo, hi], "n": int(len(stk))},
                   "all_pairs_per_pair": {"rho": rho_p, "ci": [lo_p, hi_p], "n": int(len(g))}}
    out["H4_sensitivity"] = h4

    w.to_csv(OUT / "stretch_source_only_summary.csv", index=False)
    (OUT / "stretch.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    main()

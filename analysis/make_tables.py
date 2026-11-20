"""Hypothesis tests H1-H4 + D1 and all tables (proposal §5, §10; PRD FR-7/FR-9).

Outputs (results/tables/): main_table.csv/.md, hypothesis_verdicts.json, per_source.csv,
pair_filter.csv, negative_control.csv, label_shift.csv, d1_target_only.csv, ag_table.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.frames import (by_target_state, label_shift_frame, load_pairs, load_results,
                             tb_frame, arm_means)
from src.config import RESULTS_DIR, config_hash, load_config
from src.stats import bootstrap_ci, bootstrap_spearman_ci, holm, sign_counts, wilcoxon_paired

OUT = RESULTS_DIR / "tables"


def _summ(v, cfg, seed=0):
    lo, hi = bootstrap_ci(v, n=cfg["n_bootstrap"], seed=seed)
    return {"median": float(np.median(v)), "ci_lo": lo, "ci_hi": hi, **sign_counts(v)}


def _paired(tbs: pd.DataFrame, arm_a: str, arm_b: str, k: int):
    a = tbs[(tbs.arm == arm_a) & (tbs.k == k)].set_index("target").TB
    b = tbs[(tbs.arm == arm_b) & (tbs.k == k)].set_index("target").TB
    common = a.index.intersection(b.index)
    return a[common].to_numpy(), b[common].to_numpy()


def main():
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_results()
    tb = tb_frame(df, "auroc")
    tbs = by_target_state(tb)
    ks = cfg["k_values"]
    verdicts = {"config_hash": config_hash(cfg), "n_target_states": int(tbs.target.nunique())}

    # ---------------- main table: median TB per arm x k (unit = target state)
    main_rows = []
    for (fam, arm, k), g in tbs.groupby(["family", "arm", "k"]):
        ag = by_target_state(tb, "AG")
        agv = ag[(ag.arm == arm) & (ag.k == k)].AG
        main_rows.append({"family": fam, "arm": arm, "k": k, **_summ(g.TB.to_numpy(), cfg),
                          "median_AG": float(np.median(agv))})
    main = pd.DataFrame(main_rows)

    # ---------------- H1: naive TFM pooling gives median TB <= 0 at k <= 128
    h1 = {}
    for k in [k for k in ks if k <= 128]:
        s = main[(main.arm == "T3") & (main.k == k)].iloc[0]
        h1[str(k)] = {"median_TB": s["median"], "ci": [s.ci_lo, s.ci_hi],
                      "signs": f"TB>0 in {s.n_pos} of {s.n}",
                      "rejected": bool(s.ci_lo > 0)}
    verdicts["H1"] = {
        "statement": "Naive TabPFN pooling (T3) gives median TB <= 0 at k <= 128",
        "per_k": h1,
        "verdict": "rejected" if any(v["rejected"] for v in h1.values()) else "supported",
    }

    # ---------------- H2: domain flag (T4) increases TB vs naive pooling (T3)
    raw, med = {}, {}
    for k in ks:
        a, b = _paired(tbs, "T4", "T3", k)
        raw[k], med[k] = wilcoxon_paired(a, b), float(np.median(a - b))
    adj = holm(raw)
    h2 = {str(k): {"median_diff": med[k], "p": raw[k], "p_holm": adj[k],
                   "supported": bool(adj[k] < cfg["alpha"] and med[k] > 0)} for k in ks}
    verdicts["H2"] = {
        "statement": "Adding a domain-indicator column to the TabPFN context (T4) increases TB over T3",
        "per_k": h2,
        "verdict": "supported" if any(v["supported"] for v in h2.values()) else "rejected",
    }

    # ---------------- H3: LightGBM balanced weighting (G3) TB > 0 at k >= 128 and > T3
    k3 = [k for k in ks if k >= 128]
    raw = {}
    det = {}
    for k in k3:
        g3, t3 = _paired(tbs, "G3", "T3", k)
        s = main[(main.arm == "G3") & (main.k == k)].iloc[0]
        raw[k] = wilcoxon_paired(g3, t3)
        det[k] = {"median_TB_G3": s["median"], "ci": [s.ci_lo, s.ci_hi],
                  "signs": f"TB>0 in {s.n_pos} of {s.n}",
                  "median_diff_vs_T3": float(np.median(g3 - t3))}
    adj = holm(raw)
    for k in k3:
        det[k].update(p=raw[k], p_holm=adj[k],
                      supported=bool(det[k]["ci"][0] > 0 and det[k]["median_diff_vs_T3"] > 0
                                     and adj[k] < cfg["alpha"]))
    verdicts["H3"] = {
        "statement": "LightGBM + balanced weights (G3) achieves TB > 0 at k >= 128 and beats T3",
        "per_k": {str(k): v for k, v in det.items()},
        "verdict": "supported" if all(v["supported"] for v in det.values()) else "rejected",
    }

    # ---------------- H4: prior correction loss reduction tracks |delta pi|; AUROC unchanged
    ls = label_shift_frame(df)
    ls.to_csv(OUT / "label_shift.csv", index=False)
    h4 = {}
    for fam, g in ls.groupby("family"):
        st = g.groupby("target", as_index=False)[["abs_dpi", "logloss_reduction",
                                                   "brier_reduction"]].mean()
        rho, lo, hi = bootstrap_spearman_ci(st.abs_dpi, st.logloss_reduction, n=cfg["n_bootstrap"])
        rho_b, lo_b, hi_b = bootstrap_spearman_ci(st.abs_dpi, st.brier_reduction,
                                                  n=cfg["n_bootstrap"])
        h4[fam] = {"rho_logloss": rho, "ci_logloss": [lo, hi],
                   "rho_brier": rho_b, "ci_brier": [lo_b, hi_b],
                   "median_logloss_reduction": float(g.logloss_reduction.median()),
                   "share_pairs_improved": float((g.logloss_reduction > 0).mean()),
                   "max_auroc_change": float((g.auroc_after - g.auroc_before).abs().max()),
                   "n_target_states": int(len(st)),
                   "supported": bool(lo > 0)}
    verdicts["H4"] = {
        "statement": "At k=0, EM prior correction's log-loss reduction correlates positively "
                     "with |delta pi|, leaving AUROC unchanged",
        "per_family": h4,
        "verdict": "supported" if all(v["supported"] for v in h4.values()) else "rejected",
    }

    # ---------------- D1 (descriptive): target-only TabPFN vs LightGBM
    am = arm_means(df)
    pairs = load_pairs()
    kept = pairs[pairs.kept][["source", "target"]]
    am_k = am.merge(kept, on=["source", "target"])
    d1 = (am_k[am_k.arm.isin(["T2", "G2"])].groupby(["target", "arm", "k"]).value.mean()
          .unstack("arm").reset_index())
    d1["T2_minus_G2"] = d1.T2 - d1.G2
    d1.to_csv(OUT / "d1_target_only.csv", index=False)
    verdicts["D1"] = {str(k): {"median_T2_minus_G2": float(g.T2_minus_G2.median()),
                               "T2_better_in": f"{int((g.T2_minus_G2 > 0).sum())} of {len(g)}"}
                      for k, g in d1.groupby("k")}

    # ---------------- per-source breakdown, NC, pair filter, AG
    per_source = (tb[~tb.is_nc].groupby(["source", "family", "arm", "k"])
                  .agg(median_TB=("TB", "median"), n_pos=("TB", lambda v: int((v > 0).sum())),
                       n=("TB", "size")).reset_index())
    per_source.to_csv(OUT / "per_source.csv", index=False)
    nc = tb[tb.is_nc][["source", "family", "arm", "k", "A_src", "A_tgt", "A_pool", "TB"]]
    nc.to_csv(OUT / "negative_control.csv", index=False)
    pairs.to_csv(OUT / "pair_filter.csv", index=False)
    verdicts["pair_filter"] = {"n_drawn": int(len(pairs)), "n_kept": int(pairs.kept.sum()),
                               "delta_used": float(pairs.delta_used.iloc[0])}
    verdicts["negative_control"] = {
        "max_abs_TB": float(nc.TB.abs().max()), "median_TB": float(nc.TB.median())}
    tb.to_csv(OUT / "tb_long.csv", index=False)

    main.to_csv(OUT / "main_table.csv", index=False)
    md = ["| family | arm | k | median TB | 95% CI | TB>0 | median AG |", "|---|---|---|---|---|---|---|"]
    for r in main.sort_values(["family", "arm", "k"]).itertuples():
        md.append(f"| {r.family} | {r.arm} | {r.k} | {r.median:+.4f} | [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] "
                  f"| {r.n_pos}/{r.n} | {r.median_AG:+.4f} |")
    (OUT / "main_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "hypothesis_verdicts.json").write_text(json.dumps(verdicts, indent=2), encoding="utf-8")
    print("\n".join(md))
    for h in ["H1", "H2", "H3", "H4"]:
        print(f"{h}: {verdicts[h]['verdict']}")
    return verdicts


if __name__ == "__main__":
    main()

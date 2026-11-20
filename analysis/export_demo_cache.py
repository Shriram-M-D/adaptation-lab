"""Export the small, git-tracked bundle the demo app reads (PRD §6.3).

results/demo_cache/
  summary.parquet          (source, target, is_nc, arm, k, metric) -> mean, sd, n_draws
  tb_long.parquet          per pair/arm/k TB, AG, A_src, A_tgt, A_pool (AUROC)
  main_table.csv, per_source.csv, label_shift.csv, pair_filter.csv, d1_target_only.csv
  state_sizes.csv, hypothesis_verdicts.json, stamp.json
  predictions_sample/*.npz (300 test rows per pair and k)
  figs/*.png               static fallbacks
"""
from __future__ import annotations

import json
import shutil
import time

from analysis.frames import load_results
from src.config import DEMO_CACHE, FIG_DIR, RESULTS_DIR, config_hash, load_config


def main():
    cfg = load_config()
    DEMO_CACHE.mkdir(parents=True, exist_ok=True)
    df = load_results()
    d = df[df.split == "tgt_test"]
    summ = (d.groupby(["source", "target", "is_nc", "arm", "k", "metric"], as_index=False)
             .agg(mean=("value", "mean"), sd=("value", "std"), n_draws=("value", "size")))
    summ.to_parquet(DEMO_CACHE / "summary.parquet", index=False)

    # source-only shift gap per pair, for the Story map (display only; the filter used tgt_filter)
    g = df[(df.k == 0) & (df.metric == "auroc") & df.arm.isin(["T1", "G1"])
           & df.split.isin(["src_val", "tgt_test"])]
    g = g.pivot_table(index=["source", "target", "is_nc"], columns=["arm", "split"],
                      values="value").reset_index()
    g.columns = ["_".join(c).strip("_") for c in g.columns]
    g["gap_tabpfn"] = g.T1_src_val - g.T1_tgt_test
    g["gap_lgb"] = g.G1_src_val - g.G1_tgt_test
    g.to_csv(DEMO_CACHE / "gaps.csv", index=False)

    tables = RESULTS_DIR / "tables"
    import pandas as pd
    pd.read_csv(tables / "tb_long.csv").to_parquet(DEMO_CACHE / "tb_long.parquet", index=False)
    for name in ["main_table.csv", "per_source.csv", "label_shift.csv", "pair_filter.csv",
                 "d1_target_only.csv", "hypothesis_verdicts.json", "negative_control.csv"]:
        shutil.copy(tables / name, DEMO_CACHE / name)
    shutil.copy(RESULTS_DIR / "state_sizes.csv", DEMO_CACHE / "state_sizes.csv")
    shutil.copy(RESULTS_DIR / "pairs_drawn.csv", DEMO_CACHE / "pairs_drawn.csv")

    pred_out = DEMO_CACHE / "predictions_sample"
    pred_out.mkdir(exist_ok=True)
    for f in (RESULTS_DIR / "preds").glob("*.npz"):
        shutil.copy(f, pred_out / f.name)
    fig_out = DEMO_CACHE / "figs"
    fig_out.mkdir(exist_ok=True)
    for f in FIG_DIR.glob("*.png"):
        shutil.copy(f, fig_out / f.name)

    (DEMO_CACHE / "stamp.json").write_text(json.dumps({
        "config_hash": config_hash(cfg), "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_result_rows": int(len(df))}, indent=2))
    size = sum(p.stat().st_size for p in DEMO_CACHE.rglob("*") if p.is_file()) / 1e6
    print(f"demo cache exported: {size:.1f} MB")


if __name__ == "__main__":
    main()

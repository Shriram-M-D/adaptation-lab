"""Builds notebooks/00_walkthrough.ipynb: the backup demo (PRD D-9).

It reads only results/demo_cache/, so it runs on Colab free tier or offline without a GPU.
Regenerate with: python notebooks/make_notebook.py
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

md("""# Adaptation Lab: backup walkthrough
*A model trained in one US state is deployed in another. You can label k people there. What do you do with them?*

This notebook is the fallback for the Streamlit demo. It reads only the precomputed cache in
`results/demo_cache/`, so it needs no GPU and no downloads.

**On Colab:** upload the repo (or `git clone` it), then run all cells.""")
code("""import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = Path.cwd()
while not (ROOT / "results" / "demo_cache").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
C = ROOT / "results" / "demo_cache"
summary = pd.read_parquet(C / "summary.parquet")
tb = pd.read_parquet(C / "tb_long.parquet")
main = pd.read_csv(C / "main_table.csv")
ls = pd.read_csv(C / "label_shift.csv")
gaps = pd.read_csv(C / "gaps.csv")
verdicts = json.loads((C / "hypothesis_verdicts.json").read_text())
print("cache stamp:", json.loads((C / "stamp.json").read_text()))""")

md("## 1 · Moving states hurts\nSource-only AUROC drop on each drawn target state.")
code("""g = gaps[~gaps.is_nc].sort_values("gap_lgb", ascending=False)
fig, ax = plt.subplots(figsize=(11, 3.5))
lab = g.source + "→" + g.target
ax.bar(np.arange(len(g)) - 0.2, g.gap_tabpfn, width=0.4, color="#2a78d6", label="TabPFN")
ax.bar(np.arange(len(g)) + 0.2, g.gap_lgb, width=0.4, color="#eb6834", label="LightGBM")
ax.set_xticks(range(len(g))); ax.set_xticklabels(lab, rotation=90, fontsize=8)
ax.axhline(0, color="#c3c2b7"); ax.set_ylabel("AUROC drop vs in-state"); ax.legend()
plt.tight_layout(); plt.show()""")

md("## 2 · Playground: one pair, every strategy\nChange `PAIR` and `K` and re-run.")
code("""pairs = pd.read_csv(C / "pair_filter.csv"); kept = pairs[pairs.kept]
drawn = pd.read_csv(C / "pairs_drawn.csv").merge(kept[["source", "target"]])
drawn["o"] = drawn.source.map({"CA": 0, "TX": 1, "NY": 2})
r = drawn.sort_values(["o", "draw_order"]).iloc[0]
PAIR, K = (r.source, r.target), 128
print("default pair (first kept pair in the pre-registered draw):", PAIR)""")
code("""def val(arm, k):
    kk = 0 if arm in ("T1", "G1", "T-oracle", "G-oracle") else k
    s = summary[(summary.source == PAIR[0]) & (summary.target == PAIR[1]) & (summary.arm == arm)
                & (summary.k == kk) & (summary.metric == "auroc")]
    return (s["mean"].iloc[0], s["sd"].fillna(0).iloc[0]) if len(s) else (np.nan, 0)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6), sharex=True)
for ax, fam, arms, col in [(axes[0], "TabPFN", ["T1","T2","T3","T4","T5"], "#2a78d6"),
                           (axes[1], "LightGBM", ["G1","G2","G3","G4","G5"], "#eb6834")]:
    vals = [val(a, K) for a in arms]
    ax.errorbar([v[0] for v in vals], range(len(arms)), xerr=[v[1] for v in vals], fmt="o",
                color=col, ms=9, ecolor="#52514e")
    ax.axvline(max(vals[0][0], vals[1][0]), ls="--", color="#52514e", label="score to beat")
    ax.set_yticks(range(len(arms))); ax.set_yticklabels(arms); ax.invert_yaxis()
    ax.set_title(f"{fam} · {PAIR[0]}→{PAIR[1]} · k={K}"); ax.set_xlabel("AUROC"); ax.legend()
plt.tight_layout(); plt.show()
sel = tb[(tb.source == PAIR[0]) & (tb.target == PAIR[1]) & (tb.k == K)][["family", "arm", "A_src", "A_tgt", "A_pool", "TB"]]
sel.round(4)""")

md("## 3 · Scoreboard: pre-registered hypotheses")
code("""for h in ["H1", "H2", "H3", "H4"]:
    print(f"{h}: {verdicts[h]['verdict'].upper():10s} {verdicts[h]['statement']}")
print("pair filter:", verdicts["pair_filter"], "| negative control:", verdicts["negative_control"])
main.round(4)""")
code("""from IPython.display import Image, display
for f in ["fig1_transfer_benefit", "fig2_adaptation_gain", "fig3_label_shift", "fig4_per_source"]:
    p = C / "figs" / f"{f}.png"
    if p.exists():
        display(Image(filename=str(p)))""")

md("## 4 · Label-Shift Lab: zero-label prior correction never changes AUROC")
code("""from sklearn.metrics import roc_auc_score
with np.load(C / "predictions_sample" / f"{PAIR[0]}_{PAIR[1]}_k0.npz") as _z:
    z = {key: _z[key] for key in _z.files}
for arm in ["T1", "G1"]:
    a0, a1 = roc_auc_score(z["y"], z[arm]), roc_auc_score(z["y"], z[f"P0-{arm}"])
    print(f"{arm}: AUROC before {a0:.6f} after {a1:.6f} unchanged={abs(a0-a1)<1e-12}")
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.hist(z["G1"], bins=25, alpha=.7, color="#898781", label="before")
ax.hist(z["P0-G1"], bins=25, alpha=.7, color="#eb6834", label="after correction")
ax.set_xlabel("predicted P(income > $50k)"); ax.legend(); plt.tight_layout(); plt.show()
ls.groupby("family")[["logloss_reduction", "brier_reduction"]].median()""")

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
out = Path(__file__).with_name("00_walkthrough.ipynb")
nbf.write(nb, out)
print(f"wrote {out}")

"""Figures 1-4 (PRD FR-9). Static matplotlib versions for the report; the app redraws them
interactively from the same tables.

Colour: arms within a facet use categorical slots 1-3 (blue, orange, aqua), which validate
all-pairs in the reference palette; reference lines are muted grey and dashed. Every line is
direct-labelled and a legend is present, so identity never rests on colour alone.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.frames import by_target_state, load_results, tb_frame
from src.config import FIG_DIR, RESULTS_DIR, load_config
from src.stats import bootstrap_ci

SLOTS = ["#2a78d6", "#eb6834", "#1baf7a"]
MARKERS = ["o", "s", "^"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SURFACE = "#fcfcfb"
ARM_LABEL = {
    "T3": "T3 naive pool", "T4": "T4 + domain flag", "T5": "T5 half source",
    "G3": "G3 balanced weights", "G4": "G4 + domain flag", "G5": "G5 continued boosting",
}
FAMILY_LABEL = {"tabpfn": "TabPFN (in-context)", "lgb": "LightGBM (retrained)"}

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "axes.titlecolor": INK, "legend.frameon": False,
})


def _style_k_axis(ax, ks):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.axhline(0, color=AXIS, lw=1, zorder=1)
    ax.set_xlabel("target labels k")


def _curve(ax, sub, value, ks, cfg, color, marker, label):
    med, lo, hi = [], [], []
    for k in ks:
        v = sub[sub.k == k][value].to_numpy()
        med.append(np.median(v))
        a, b = bootstrap_ci(v, n=2000, seed=0)  # bands for display; tests use n_bootstrap
        lo.append(a)
        hi.append(b)
    ax.fill_between(ks, lo, hi, color=color, alpha=0.15, lw=0)
    ax.plot(ks, med, color=color, lw=2, marker=marker, ms=7, label=label,
            markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3)
    return label.split(" ", 1)[0], med[-1]


def _end_labels(ax, ends, x):
    """Direct labels at the line ends, nudged apart so close lines don't collide."""
    if not ends:
        return
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.06
    ends = sorted(ends, key=lambda e: e[1])
    ys = [ends[0][1]]
    for _, y in ends[1:]:
        ys.append(max(y, ys[-1] + gap))
    for (text, _), y in zip(ends, ys):
        ax.annotate(text, (x, y), xytext=(8, 0), textcoords="offset points", va="center",
                    color=INK2, fontsize=9, annotation_clip=False)


def fig_tb_ag(tb, cfg, value, fname, title, ylabel):
    ks = cfg["k_values"]
    tbs = by_target_state(tb, value)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    all_ends = []
    for ax, fam in zip(axes, ["tabpfn", "lgb"]):
        arms = sorted(tbs[tbs.family == fam].arm.unique())
        ends = [_curve(ax, tbs[(tbs.family == fam) & (tbs.arm == arm)], value, ks, cfg,
                       SLOTS[i], MARKERS[i], ARM_LABEL[arm]) for i, arm in enumerate(arms)]
        all_ends.append((ax, ends))
        if value == "AG":  # sample-efficiency reference: target-only vs source-only
            t = tb[(tb.family == fam) & (~tb.is_nc)].drop_duplicates(["source", "target", "k"])
            t = t.assign(TGT=t.A_tgt - t.A_src).groupby(["target", "k"], as_index=False).TGT.mean()
            ax.plot(ks, [t[t.k == k].TGT.median() for k in ks], color=MUTED, lw=1.5, ls="--",
                    label="target-only (ref.)")
        _style_k_axis(ax, ks)
        ax.set_title(FAMILY_LABEL[fam], loc="left", fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5)
    for ax, ends in all_ends:  # after both panels exist, so the shared y-limits are final
        _end_labels(ax, ends, ks[-1])
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, fname)


def fig_label_shift(ls, verdicts):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, fam in zip(axes, ["tabpfn", "lgb"]):
        g = ls[ls.family == fam]
        st = g.groupby("target", as_index=False)[["abs_dpi", "logloss_reduction"]].mean()
        ax.scatter(st.abs_dpi, st.logloss_reduction, s=46, color=SLOTS[0],
                   edgecolor=SURFACE, linewidth=1.5, zorder=3)
        for r in st.itertuples():
            ax.annotate(r.target, (r.abs_dpi, r.logloss_reduction), xytext=(4, 3),
                        textcoords="offset points", fontsize=7.5, color=MUTED)
        h = verdicts["H4"]["per_family"][fam]
        ax.set_title(f"{FAMILY_LABEL[fam]}   ρ = {h['rho_logloss']:+.2f} "
                     f"[{h['ci_logloss'][0]:+.2f}, {h['ci_logloss'][1]:+.2f}]",
                     loc="left", fontsize=10.5)
        ax.axhline(0, color=AXIS, lw=1, zorder=1)
        ax.set_xlabel("|π_target − π_source|  (class-balance shift)")
    axes[0].set_ylabel("log-loss reduction from prior correction")
    fig.suptitle("Zero-label prior correction vs label shift (one dot per target state)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, "fig3_label_shift")


def fig_per_source(tb, cfg):
    ks = cfg["k_values"]
    srcs = cfg["sources"]
    fig, axes = plt.subplots(len(srcs), 2, figsize=(10, 2.6 * len(srcs)), sharex=True, sharey=True)
    real = tb[~tb.is_nc]
    for r, s in enumerate(srcs):
        for c, fam in enumerate(["tabpfn", "lgb"]):
            ax = axes[r, c]
            sub = real[(real.source == s) & (real.family == fam)]
            for i, arm in enumerate(sorted(sub.arm.unique())):
                a = sub[sub.arm == arm]
                ax.plot(ks, [a[a.k == k].TB.median() for k in ks], color=SLOTS[i], lw=2,
                        marker=MARKERS[i], ms=6, label=ARM_LABEL[arm],
                        markeredgecolor=SURFACE, markeredgewidth=1.2)
            _style_k_axis(ax, ks)
            n = sub.target.nunique()
            ax.set_title(f"source {s} · {FAMILY_LABEL[fam]} · {n} targets", loc="left", fontsize=9.5)
            if r == 0:
                ax.legend(fontsize=7.5, loc="lower right")
            if c == 0:
                ax.set_ylabel("median TB (AUROC)")
    fig.suptitle("Transfer benefit by source state", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    _save(fig, "fig4_per_source")


def _save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=160)
    fig.savefig(FIG_DIR / f"{name}.svg")
    plt.close(fig)
    print(f"wrote {name}")


def main():
    cfg = load_config()
    df = load_results()
    tb = tb_frame(df, "auroc")
    verdicts = json.loads((RESULTS_DIR / "tables" / "hypothesis_verdicts.json").read_text())
    ls = pd.read_csv(RESULTS_DIR / "tables" / "label_shift.csv")
    fig_tb_ag(tb, cfg, "TB", "fig1_transfer_benefit",
              "Transfer benefit: does mixing beat the better ingredient?",
              "median TB (AUROC), 95% CI")
    fig_tb_ag(tb, cfg, "AG", "fig2_adaptation_gain",
              "Adaptation gain over source-only", "median AG (AUROC), 95% CI")
    fig_label_shift(ls, verdicts)
    fig_per_source(tb, cfg)


if __name__ == "__main__":
    main()

"""Tidy frames derived from results/results.parquet. Everything downstream (tables, figures,
demo cache) is computed from these, so the analysis has one source of truth."""
from __future__ import annotations

import pandas as pd

from src.config import RESULTS_DIR
from src.stats import FAMILY_ARMS, adaptation_gain, transfer_benefit

POOL_ARMS = [a for d in FAMILY_ARMS.values() for a in d["pool"]]
TARGET_ONLY = {d["tgt"] for d in FAMILY_ARMS.values()}


def load_results() -> pd.DataFrame:
    return pd.read_parquet(RESULTS_DIR / "results.parquet")


def load_pairs() -> pd.DataFrame:
    return pd.read_csv(RESULTS_DIR / "pairs.csv")


def arm_means(df: pd.DataFrame, metric: str = "auroc") -> pd.DataFrame:
    """Mean over draws per (source, target, arm, k) on tgt_test."""
    d = df[(df.split == "tgt_test") & (df.metric == metric)]
    return (d.groupby(["source", "target", "is_nc", "arm", "k"], as_index=False)
             .agg(value=("value", "mean"), sd=("value", "std"), n_draws=("value", "size")))


def tb_frame(df: pd.DataFrame, metric: str = "auroc", kept_only: bool = True) -> pd.DataFrame:
    """One row per (source, target, family, arm, k) with A_src, A_tgt, A_pool, TB, AG, oracle gap.

    For loss metrics (lower is better) the sign is flipped so that positive = better throughout.
    """
    m = arm_means(df, metric)
    sign = -1.0 if metric in ("logloss", "brier", "ece") else 1.0
    m["value"] = sign * m["value"]
    if kept_only:
        pairs = load_pairs()
        keep = set(map(tuple, pairs[pairs.kept][["source", "target"]].to_numpy()))
        m = m[m.is_nc | m[["source", "target"]].apply(tuple, axis=1).isin(keep)]
    rows = []
    for fam, d in FAMILY_ARMS.items():
        src = m[(m.arm == d["src"]) & (m.k == 0)][["source", "target", "value"]] \
            .rename(columns={"value": "A_src"})
        tgt = m[m.arm == d["tgt"]][["source", "target", "k", "value"]].rename(columns={"value": "A_tgt"})
        ora_arm = "T-oracle" if fam == "tabpfn" else "G-oracle"
        ora = m[m.arm == ora_arm][["source", "target", "value"]].rename(columns={"value": "A_oracle"})
        for arm in d["pool"]:
            pool = m[m.arm == arm][["source", "target", "is_nc", "k", "value", "sd"]] \
                .rename(columns={"value": "A_pool", "sd": "A_pool_sd"})
            x = pool.merge(src, on=["source", "target"]).merge(tgt, on=["source", "target", "k"]) \
                .merge(ora, on=["source", "target"], how="left")
            x["family"], x["arm"] = fam, arm
            rows.append(x)
    out = pd.concat(rows, ignore_index=True)
    out["TB"] = transfer_benefit(out.A_pool, out.A_src, out.A_tgt)
    out["AG"] = adaptation_gain(out.A_pool, out.A_src)
    out["oracle_gap"] = out.A_oracle - out.A_src
    out["metric"] = metric
    return out


def by_target_state(tb: pd.DataFrame, value: str = "TB") -> pd.DataFrame:
    """Primary unit of analysis: average across sources for target states drawn more than once."""
    real = tb[~tb.is_nc]
    return real.groupby(["family", "arm", "k", "target"], as_index=False)[value].mean()


def label_shift_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Per pair (all drawn pairs, k=0): |delta pi| and loss reductions from EM prior correction."""
    d = df[(df.k == 0) & (df.split == "tgt_test") & (~df.is_nc)]
    w = d.pivot_table(index=["source", "target"], columns=["arm", "metric"], values="value")
    rows = []
    for fam, src_arm in (("tabpfn", "T1"), ("lgb", "G1")):
        p0 = f"P0-{src_arm}"
        x = pd.DataFrame({
            "family": fam,
            "abs_dpi": (w[("META", "pi_tgt")] - w[("META", "pi_src")]).abs(),
            "pi_src": w[("META", "pi_src")], "pi_tgt": w[("META", "pi_tgt")],
            "pi_est": w[(p0, "pi_est")],
            "logloss_before": w[(src_arm, "logloss")], "logloss_after": w[(p0, "logloss")],
            "brier_before": w[(src_arm, "brier")], "brier_after": w[(p0, "brier")],
            "acc_before": w[(src_arm, "acc")], "acc_after": w[(p0, "acc")],
            "auroc_before": w[(src_arm, "auroc")], "auroc_after": w[(p0, "auroc")],
        }).reset_index()
        rows.append(x)
    out = pd.concat(rows, ignore_index=True)
    out["logloss_reduction"] = out.logloss_before - out.logloss_after
    out["brier_reduction"] = out.brier_before - out.brier_after
    return out

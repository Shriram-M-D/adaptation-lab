"""Timing pilot (proposal Day 2, PRD Phase 1).

Times TabPFN at the context sizes the grid actually uses, records the earlier 8k-context
measurement that motivated N_src = 4,000, and extrapolates the full-grid cost.
Writes results/pilot_timing.json.
"""
from __future__ import annotations

import json
import time

import numpy as np

from .config import RESULTS_DIR, load_config
from .data import load_state

# Measured on the RTX 3050 6 GB laptop GPU (fit_with_cache, 2,000 test rows) before N_src was
# reduced. Peak memory above the card's 6 GB spills into shared system memory, hence the slowdown.
EARLIER_8K_MEASUREMENT = {
    "n_estimators=4, ctx 8512": {"seconds": 98.3, "peak_gib": 7.72},
    "n_estimators=8, ctx 8512": {"seconds": 227.0, "peak_gib": 8.28},
    "n_estimators=4, ctx 4512": {"seconds": 10.1, "peak_gib": 3.89},
    "n_estimators=8, ctx 4512": {"seconds": 19.9, "peak_gib": 4.17},
    "n_estimators=4, ctx 512": {"seconds": 1.4, "peak_gib": 0.51},
}


def run_pilot(cfg: dict | None = None, reps: int = 2):
    from . import arms_tabpfn as T
    try:
        from . import arms_lgb as G
    except ImportError:
        G = None

    cfg = cfg or load_config()
    X, y, _ = load_state("CA")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(y))
    n = cfg["n_src_train"]
    tr, te, k_idx = idx[:n], idx[n:n + 2000], idx[n + 2000:n + 2512]
    T.predict(X[tr[:500]], y[tr[:500]], X[te[:100]], cfg)  # warm-up (weights load, CUDA init)

    timings = {}
    for label, ctx in [("T1_src", tr), ("T3_src+512", np.concatenate([tr, k_idx])),
                       ("T5_halfsrc+512", np.concatenate([tr[: cfg["n_src_t5"]], k_idx])),
                       ("T2_512", k_idx)]:
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            T.predict(X[ctx], y[ctx], X[te], cfg)
            ts.append(time.perf_counter() - t0)
        timings[label] = float(np.median(ts))
        print(f"TabPFN {label} ({len(ctx)} ctx): {timings[label]:.2f}s", flush=True)

    if G is not None:
        t0 = time.perf_counter()
        G.arm_G3(X[tr], y[tr], X[k_idx], y[k_idx], X[te], cfg)
        timings["lgb_G3"] = time.perf_counter() - t0
        print(f"LightGBM G3: {timings['lgb_G3']:.2f}s")
    else:
        timings["lgb_G3"] = 1.0  # conservative placeholder until the LightGBM arms exist

    n_pairs = len(cfg["sources"]) * (cfg["n_targets_per_source"] + 1)  # + NC pseudo-pairs
    per_cell = 2 * timings["T3_src+512"] + timings["T5_halfsrc+512"] + timings["T2_512"] \
        + 4 * timings["lgb_G3"]
    n_cells = n_pairs * len(cfg["k_values"]) * cfg["n_draws"]
    est_h = (n_cells * per_cell + n_pairs * 3 * timings["T1_src"]) / 3600
    out = {"timings_s": timings, "n_cells_upper_bound": n_cells,
           "est_grid_hours_upper_bound": est_h, "earlier_measurements": EARLIER_8K_MEASUREMENT,
           "tabpfn_settings": cfg["tabpfn"], "n_src_train": n}
    try:
        import torch
        out["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    except Exception:
        out["device"] = "unknown"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "pilot_timing.json").write_text(json.dumps(out, indent=2))
    print(f"estimated grid time (all pairs kept, upper bound): {est_h:.2f} h on {out['device']}")
    return out

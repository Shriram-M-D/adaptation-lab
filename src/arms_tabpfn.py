"""TabPFN arms (T1-T5 are built in grid.py from this one primitive).

"Fitting" TabPFN = storing the context; adding k target rows = editing the context.
Pinned to the TabPFN **v2** classifier weights (proposal §8.1): v2 is ungated on HuggingFace,
whereas v2.5+ require a separate license acceptance. Default settings, never tuned.
"""
from __future__ import annotations

import os
import warnings
from functools import lru_cache

import numpy as np

# With fit_mode="fit_with_cache", test rows are chunked automatically; keep chunks small so the
# peak stays inside a 6 GB laptop GPU.
os.environ.setdefault("TABPFN_MAX_BATCHED_TEST_ROWS", "1000")

MODEL_VERSION = "v2"


@lru_cache(maxsize=1)
def _device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def make_model(cfg: dict):
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion

    tc = cfg.get("tabpfn", {})
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2, random_state=tc.get("random_state", 0), device=_device(),
        n_estimators=tc.get("n_estimators", "auto"),
        fit_mode=tc.get("fit_mode", "fit_preprocessors"))


def predict(Xc: np.ndarray, yc: np.ndarray, Xq: np.ndarray, cfg: dict) -> np.ndarray:
    """Context (Xc, yc) -> P(y=1) for query rows Xq. Query rows attend only to the context,
    so predictions for a row do not depend on which other rows are in the query batch."""
    m = make_model(cfg)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit(Xc, yc)
            return m.predict_proba(Xq)[:, 1]
    finally:
        del m  # release the KV cache: on a 6 GB card, leftovers push the next call into
        _free_gpu()  # shared system memory, which is ~6x slower


def _free_gpu():
    if _device() == "cuda":
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()

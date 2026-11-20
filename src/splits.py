"""Source/target splits and stratified k-shot draws (proposal §7.4, PRD FR-3).

All splits are index arrays into the state's arrays and are asserted disjoint (sanity S4).
k-draws are stratified so both classes are always present (sanity S5).
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np


def stable_seed(*parts) -> int:
    """Deterministic seed from arbitrary parts (Python's hash() is salted per process)."""
    return zlib.crc32("|".join(map(str, parts)).encode()) & 0x7FFFFFFF


def assert_disjoint(named: dict[str, np.ndarray]) -> None:
    items = list(named.items())
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            (na, a), (nb, b) = items[i], items[j]
            overlap = np.intersect1d(a, b)
            assert len(overlap) == 0, f"splits {na} and {nb} overlap in {len(overlap)} rows"


@dataclass
class SourceSplit:
    train: np.ndarray
    val: np.ndarray
    heldout: np.ndarray  # remaining rows: used as the pseudo-target for the negative control


@dataclass
class TargetSplit:
    pool: np.ndarray
    filter: np.ndarray
    test: np.ndarray
    oracle: np.ndarray


def split_source(n: int, cfg: dict, state: str) -> SourceSplit:
    rng = np.random.default_rng(stable_seed(cfg["seed"], "source", state))
    idx = rng.permutation(n)
    a, b = cfg["n_src_train"], cfg["n_src_train"] + cfg["n_src_val"]
    assert n >= b + 6000, f"source {state} too small ({n})"
    s = SourceSplit(train=idx[:a], val=idx[a:b], heldout=idx[b:])
    assert_disjoint({"src_train": s.train, "src_val": s.val, "src_heldout": s.heldout})
    return s


def split_target(n: int, cfg: dict, key: str) -> TargetSplit:
    """Split a target state (or a pseudo-target) of n rows.

    test and filter have fixed sizes; pool is up to tgt_pool_max (at least tgt_pool_min);
    the oracle gets the rest, capped at tgt_oracle_max.
    """
    rng = np.random.default_rng(stable_seed(cfg["seed"], "target", key))
    idx = rng.permutation(n)
    n_test, n_filt = cfg["tgt_test"], cfg["tgt_filter"]
    rest = n - n_test - n_filt
    assert rest >= cfg["tgt_pool_min"] + 500, f"target {key} too small ({n})"
    n_pool = int(min(cfg["tgt_pool_max"], max(cfg["tgt_pool_min"], rest // 2)))
    test = idx[:n_test]
    filt = idx[n_test:n_test + n_filt]
    pool = idx[n_test + n_filt:n_test + n_filt + n_pool]
    oracle = idx[n_test + n_filt + n_pool:][: cfg["tgt_oracle_max"]]
    t = TargetSplit(pool=pool, filter=filt, test=test, oracle=oracle)
    assert_disjoint({"tgt_pool": t.pool, "tgt_filter": t.filter, "tgt_test": t.test,
                     "tgt_oracle": t.oracle})
    return t


def draw_k(pool_idx: np.ndarray, y: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Stratified k-shot draw from the pool: class ratio matches the pool, >= 2 of each class."""
    rng = np.random.default_rng(seed)
    pos = pool_idx[y[pool_idx] == 1]
    neg = pool_idx[y[pool_idx] == 0]
    n_pos = int(round(k * len(pos) / len(pool_idx)))
    n_pos = min(max(2, n_pos), k - 2, len(pos))
    n_neg = k - n_pos
    assert n_neg <= len(neg), "pool too small for requested k"
    out = np.concatenate([rng.choice(pos, n_pos, replace=False),
                          rng.choice(neg, n_neg, replace=False)])
    return rng.permutation(out)

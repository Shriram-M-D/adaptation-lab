"""ACS Income data pipeline (proposal §7.1-7.2, PRD FR-1).

Each state is downloaded once with folktables, converted to the 10 ACSIncome features with
ordinal integer codes, and cached as parquet with a stable ``row_id``. Raw CSVs are deleted
after conversion to save disk.
"""
from __future__ import annotations

import shutil
from functools import lru_cache

import numpy as np
import pandas as pd

from .config import CACHE_DIR, DATA_DIR, load_config

FEATURES = ["AGEP", "COW", "SCHL", "MAR", "OCCP", "POBP", "RELP", "WKHP", "SEX", "RAC1P"]
CATEGORICAL = ["COW", "MAR", "OCCP", "POBP", "RELP", "RAC1P"]

ALL_STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "FL", "GA", "HI", "ID", "IL", "IN", "IA",
    "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH", "NJ",
    "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD", "TN", "TX", "UT", "VT",
    "VA", "WA", "WV", "WI", "WY",  # DC is not in folktables
]

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts",
    "MI": "Michigan", "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico",
    "NY": "New York", "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
    "DC": "District of Columbia",
}


def _cache_path(state: str):
    return CACHE_DIR / f"{state}.parquet"


def download_state(state: str, cfg: dict | None = None) -> pd.DataFrame:
    """Download one state via folktables, convert to ACSIncome features, cache to parquet."""
    from folktables import ACSDataSource, ACSIncome

    cfg = cfg or load_config()
    raw_dir = DATA_DIR / "raw"
    src = ACSDataSource(survey_year=cfg["survey_year"], horizon=cfg["horizon"],
                        survey="person", root_dir=str(raw_dir))
    df = src.get_data(states=[state], download=True)
    X, y, _ = ACSIncome.df_to_numpy(df)
    out = pd.DataFrame(np.rint(X).astype(np.int32), columns=ACSIncome.features)[FEATURES]
    out["y"] = y.astype(np.int8)
    out.insert(0, "row_id", np.arange(len(out), dtype=np.int64))
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(_cache_path(state), index=False)
    shutil.rmtree(raw_dir, ignore_errors=True)  # keep disk usage small
    return out


@lru_cache(maxsize=64)
def load_state_df(state: str) -> pd.DataFrame:
    path = _cache_path(state)
    if not path.exists():
        return download_state(state)
    return pd.read_parquet(path)


def load_state(state: str):
    """Return (X float32 [n, 10], y int [n], row_id int64 [n]) from the parquet cache."""
    df = load_state_df(state)
    return (df[FEATURES].to_numpy(np.float32), df["y"].to_numpy(np.int64),
            df["row_id"].to_numpy(np.int64))


def state_sizes() -> pd.DataFrame:
    rows = []
    for s in ALL_STATES:
        if _cache_path(s).exists():
            df = load_state_df(s)
            rows.append({"state": s, "name": STATE_NAMES[s], "n_rows": len(df),
                         "pos_rate": float(df["y"].mean())})
    return pd.DataFrame(rows)


def download_all(states=None) -> pd.DataFrame:
    states = states or ALL_STATES
    for s in states:
        if _cache_path(s).exists():
            continue
        print(f"downloading {s} ...", flush=True)
        download_state(s)
    sizes = state_sizes()
    from .config import RESULTS_DIR
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sizes.to_csv(RESULTS_DIR / "state_sizes.csv", index=False)
    return sizes

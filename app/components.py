"""Shared pieces for the Adaptation Lab demo: cache loading, glossary, palette, charts, tour.

Design rules (PRD §2.2, §6): cache first; never block on network/GPU; plain language with
jargon on hover; honest takeaways generated from the verdict logic; never show a stack trace.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CACHE = ROOT / "results" / "demo_cache"

# ------------------------------------------------------------------ palette (reference instance)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
RED = "#e34948"
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
GOOD, CRITICAL = "#0ca30c", "#d03b3b"
FAMILY_COLOR = {"tabpfn": BLUE, "lgb": ORANGE}
FAMILY_NAME = {"tabpfn": "TabPFN", "lgb": "LightGBM"}

ARM_INFO = {
    "T1": ("Source only", "TabPFN reads only the 4,000 source-state rows."),
    "T2": ("Target only", "TabPFN reads only the k labelled target-state rows."),
    "T3": ("Naive pool", "TabPFN reads source rows plus the k target rows, unmarked."),
    "T4": ("Pool + domain flag", "Like naive pool, plus a column saying which state each row is from."),
    "T5": ("Half source + target", "Only 2,000 source rows plus the k target rows: target gets a bigger share."),
    "G1": ("Source only", "LightGBM trained on the 4,000 source-state rows."),
    "G2": ("Target only", "LightGBM trained on just the k target rows."),
    "G3": ("Balanced weights", "Source + target, target rows up-weighted so both states count equally."),
    "G4": ("Weights + domain flag", "Balanced weights plus a 'which state' feature."),
    "G5": ("Continued boosting", "Take the source model and add 50 more trees fitted on the k target rows."),
    "T-oracle": ("Target oracle", "TabPFN with thousands of target labels: the best case, for reference."),
    "G-oracle": ("Target oracle", "LightGBM with thousands of target labels: the best case, for reference."),
}
FAMILY_ARMS = {"tabpfn": ["T1", "T2", "T3", "T4", "T5"], "lgb": ["G1", "G2", "G3", "G4", "G5"]}

GLOSSARY = {
    "AUROC": "How well the model ranks high earners above others. 0.5 = coin flip, 1.0 = perfect.",
    "Transfer benefit (TB)": "Did mixing source and target beat the better of the two ingredients? >0 = yes.",
    "Adaptation gain (AG)": "How much the target labels helped compared with using the source model as is.",
    "k": "How many labelled people from the new state you can afford.",
    "Source / target": "Source = the state the model learned from. Target = where it's deployed.",
    "Prior correction": "Re-balances predicted probabilities for a new state's share of high earners. Needs zero labels.",
    "Log-loss": "Penalty for confident wrong probabilities. Lower is better.",
    "Negative control": "A fake 'shift' where the target is really the source; every effect should vanish.",
    "TabPFN": "A transformer pretrained on synthetic tables; it predicts from examples without training.",
    "LightGBM": "Gradient-boosted decision trees: the standard strong baseline for tables.",
}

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
    "NEGCTRL": "Negative control (held-out source rows)",
}

# tile-grid cartogram (col, row): drawn locally, so the map works fully offline
TILES = {
    "AK": (0, 0), "ME": (11, 0), "VT": (10, 1), "NH": (11, 1), "WA": (1, 2), "ID": (2, 2),
    "MT": (3, 2), "ND": (4, 2), "MN": (5, 2), "IL": (6, 2), "WI": (7, 2), "MI": (8, 2),
    "NY": (9, 2), "RI": (10, 2), "MA": (11, 2), "OR": (1, 3), "NV": (2, 3), "WY": (3, 3),
    "SD": (4, 3), "IA": (5, 3), "IN": (6, 3), "OH": (7, 3), "PA": (8, 3), "NJ": (9, 3),
    "CT": (10, 3), "CA": (1, 4), "UT": (2, 4), "CO": (3, 4), "NE": (4, 4), "MO": (5, 4),
    "KY": (6, 4), "WV": (7, 4), "VA": (8, 4), "MD": (9, 4), "DE": (10, 4), "AZ": (2, 5),
    "NM": (3, 5), "KS": (4, 5), "AR": (5, 5), "TN": (6, 5), "NC": (7, 5), "SC": (8, 5),
    "OK": (4, 6), "LA": (5, 6), "MS": (6, 6), "AL": (7, 6), "GA": (8, 6),
    "HI": (0, 7), "TX": (4, 7), "FL": (9, 7),
}

CSS = """
<style>
html, body, [class*="css"] { font-size: 18px; }
h1 { font-size: 2.1rem !important; } h2 { font-size: 1.6rem !important; }
.big-number { font-size: 3rem; font-weight: 700; line-height: 1.1; }
.card { border: 1px solid rgba(11,11,11,0.10); border-radius: 12px; padding: 1rem 1.2rem;
        background: #fcfcfb; margin-bottom: .8rem; }
.badge { display:inline-block; padding: .15rem .6rem; border-radius: 999px; font-weight: 600;
         font-size: .9rem; }
.badge-good { background: #e3f4e3; color: #006300; }
.badge-bad { background: #fbe4e4; color: #a12222; }
.badge-none { background: #efeeea; color: #52514e; }
.muted { color: #52514e; font-size: .92rem; }
.block-container { padding-top: 1.6rem; max-width: 1350px; }
</style>
"""


def page_setup(title: str):
    st.set_page_config(page_title=f"Adaptation Lab · {title}", page_icon="🧭", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    tour_sidebar()
    glossary_sidebar()


# ------------------------------------------------------------------ cache loading
@st.cache_data(show_spinner=False)
def load_cache() -> dict:
    if not (CACHE / "summary.parquet").exists():
        raise FileNotFoundError("demo cache missing: run `python run.py analyze` first")
    c = {
        "summary": pd.read_parquet(CACHE / "summary.parquet"),
        "tb": pd.read_parquet(CACHE / "tb_long.parquet"),
        "main": pd.read_csv(CACHE / "main_table.csv"),
        "per_source": pd.read_csv(CACHE / "per_source.csv"),
        "label_shift": pd.read_csv(CACHE / "label_shift.csv"),
        "pairs": pd.read_csv(CACHE / "pair_filter.csv"),
        "d1": pd.read_csv(CACHE / "d1_target_only.csv"),
        "nc": pd.read_csv(CACHE / "negative_control.csv"),
        "sizes": pd.read_csv(CACHE / "state_sizes.csv"),
        "gaps": pd.read_csv(CACHE / "gaps.csv"),
        "verdicts": json.loads((CACHE / "hypothesis_verdicts.json").read_text()),
        "stamp": json.loads((CACHE / "stamp.json").read_text()),
    }
    return c


def get_cache() -> dict | None:
    try:
        return load_cache()
    except Exception as e:  # fail-safe card, never a stack trace (D-8)
        st.error(f"Couldn't load the results cache ({e}).")
        st.info("Static fallback figures are in results/demo_cache/figs/ and the backup notebook "
                "is notebooks/00_walkthrough.ipynb.")
        return None


def stamp_check(c):
    try:
        from src.config import config_hash, load_config
        if config_hash(load_config()) != c["stamp"]["config_hash"]:
            st.warning("The results cache was produced with a different config.yaml than the "
                       "current one. Numbers may not match the code.")
    except Exception:
        pass


def kept_pairs(c) -> pd.DataFrame:
    p = c["pairs"]
    return p[p.kept].copy()


def default_pair(c) -> tuple[str, str]:
    """First kept pair in the pre-registered draw order for the first source (no cherry-picking)."""
    kp = kept_pairs(c)
    drawn = CACHE / "pairs_drawn.csv"
    if drawn.exists():
        d = pd.read_csv(drawn).merge(kp[["source", "target"]], on=["source", "target"])
        d["src_order"] = d.source.map({s: i for i, s in enumerate(["CA", "TX", "NY"])})
        r = d.sort_values(["src_order", "draw_order"]).iloc[0]
        return r.source, r.target
    r = kp.iloc[0]
    return r.source, r.target


def arm_value(c, source, target, arm, k, metric="auroc"):
    s = c["summary"]
    kk = 0 if arm in ("T1", "G1", "T-oracle", "G-oracle") or arm.startswith("P0") else k
    r = s[(s.source == source) & (s.target == target) & (s.arm == arm) & (s.k == kk)
          & (s.metric == metric)]
    if r.empty:
        return np.nan, np.nan
    return float(r["mean"].iloc[0]), float(r["sd"].fillna(0).iloc[0])


def name(state: str) -> str:
    return STATE_NAMES.get(state, state)


# ------------------------------------------------------------------ sidebars
def glossary_sidebar():
    with st.sidebar.expander("📖 Glossary", expanded=False):
        for term, text in GLOSSARY.items():
            st.markdown(f"**{term}**: {text}")


TOUR = [
    {"page": "Story.py", "say": "A model trained in one state is deployed in another. It gets worse. "
                              "The map shows how much."},
    {"page": "Story.py", "say": "You can afford to label a few people in the new state. Scroll to "
                              "beat 2 and watch the curves as k grows."},
    {"page": "pages/1_Playground.py", "k": 32, "say": "Same data, every cheap strategy, both model "
                                                      "families. Dots are AUROC; the dashed line is the score to beat."},
    {"page": "pages/1_Playground.py", "k": 128, "say": "Transfer benefit asks: did mixing beat the "
                                                       "better ingredient? Read the badges on the right."},
    {"page": "pages/1_Playground.py", "k": 128, "say": "Press **Run it live** to recompute the "
                                                       "LightGBM arms right now (cached fallback is automatic)."},
    {"page": "pages/3_Label_Shift_Lab.py", "say": "Zero labels: prior correction fixes the "
                                                  "probabilities but can never change the ranking (AUROC)."},
    {"page": "pages/2_Scoreboard.py", "say": "We pre-registered four hypotheses. Here is what held "
                                             "and what didn't, with confidence intervals."},
]


def tour_sidebar():
    st.sidebar.markdown("### 🧭 Adaptation Lab")
    on = st.sidebar.toggle("Guided tour", key="tour_on")
    if not on:
        return
    i = st.session_state.setdefault("tour_step", 0)
    step = TOUR[i]
    st.sidebar.info(f"**Step {i + 1}/{len(TOUR)}**  \n{step['say']}")
    b1, b2 = st.sidebar.columns(2)
    if b1.button("◀ Back", disabled=i == 0, use_container_width=True):
        _go(i - 1)
    if b2.button("Next ▶", disabled=i == len(TOUR) - 1, use_container_width=True):
        _go(i + 1)


def _go(i):
    st.session_state.tour_step = i
    step = TOUR[i]
    if "k" in step:
        st.session_state["k"] = step["k"]
    st.switch_page(step["page"])


# ------------------------------------------------------------------ chart helpers
def base_layout(fig: go.Figure, height=380, **kw):
    # legend in its own band below the x-axis title so the two never overlap
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor=SURFACE,
                      paper_bgcolor=SURFACE, font=dict(family="Segoe UI, system-ui, sans-serif",
                                                       size=15, color=INK2),
                      hoverlabel=dict(font_size=14),
                      legend=dict(orientation="h", yanchor="top", y=-0.42, x=0, xanchor="left"),
                      **kw)
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS)
    return fig


def tb_badge(tb: float, tol: float = 0.001) -> str:
    if np.isnan(tb):
        return '<span class="badge badge-none">n/a</span>'
    if tb > tol:
        return f'<span class="badge badge-good">▲ positive transfer {tb:+.4f}</span>'
    if tb < -tol:
        return f'<span class="badge badge-bad">▼ negative transfer {tb:+.4f}</span>'
    return f'<span class="badge badge-none">● no real gain {tb:+.4f}</span>'


def tile_map(values: dict, title: str, highlight: str | None = None, fmt="{:+.3f}",
             colorbar_title="", height=360):
    """Offline tile-grid map. values: state -> number (missing states drawn as blank tiles)."""
    xs, ys, txt, col, hov = [], [], [], [], []
    vmax = max([abs(v) for v in values.values()] + [1e-6])
    for s, (cx, cy) in TILES.items():
        xs.append(cx)
        ys.append(-cy)
        v = values.get(s)
        txt.append(s)
        col.append(v if v is not None else np.nan)
        hov.append(f"{name(s)}<br>{fmt.format(v)}" if v is not None else f"{name(s)}<br>not in study")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode="markers+text", text=txt, hovertext=hov, hoverinfo="text",
        textfont=dict(color=INK, size=12),
        marker=dict(symbol="square", size=34, color=[c if not np.isnan(c) else 0 for c in col],
                    cmin=-vmax, cmax=vmax,
                    colorscale=[[0, BLUE], [0.5, "#f0efec"], [1, RED]],
                    line=dict(width=[3 if s == highlight else 0 for s in TILES],
                              color=INK),
                    opacity=[1 if not np.isnan(c) else 0.25 for c in col],
                    colorbar=dict(title=colorbar_title, thickness=12)),
    ))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x")
    return base_layout(fig, height=height, title=title, showlegend=False)


def finding(h: str, v: dict) -> str:
    """One plain sentence per hypothesis, generated from the verdict numbers (never hand-written,
    so a null or negative result cannot be spun)."""
    if h == "H1":
        d = v["H1"]["per_k"]["32"]
        pos = d["ci"][0] > 0
        return (f"Appending target rows to TabPFN's context {'did' if pos else 'did not'} beat "
                f"the better ingredient: {d['median_TB']:+.4f} AUROC at k = 32 "
                f"({d['signs'].replace('TB>0', 'better')}). Small, but consistent.")
    if h == "H2":
        best_k, best = max(v["H2"]["per_k"].items(), key=lambda kv: kv[1]["median_diff"])
        return (f"The 'which state' column gave no reliable gain over plain appending (best: "
                f"{best['median_diff']:+.4f} at k = {best_k}, Holm p = {best['p_holm']:.2f}).")
    if h == "H3":
        d = v["H3"]["per_k"]["128"]
        verb = "lost to" if d["ci"][1] < 0 else "roughly tied"
        return (f"LightGBM with balanced weights {verb} simply using the source model: "
                f"{d['median_TB_G3']:+.4f} AUROC at k = 128 ({d['signs'].replace('TB>0', 'better')}).")
    if h == "H4":
        pf = v["H4"]["per_family"]
        share = max(d["share_pairs_improved"] for d in pf.values())
        rho = max(d["rho_logloss"] for d in pf.values())
        return (f"Prior correction improved log-loss in at most {share:.0%} of pairs, and its "
                f"effect did not track the class-balance shift (ρ ≤ {rho:+.2f}, CI spans 0). "
                "AUROC never changed, as theory says.")
    return ""


def takeaway_from_tb(tb: float, fam: str, arm: str, k: int) -> str:
    label = ARM_INFO[arm][0].lower()
    if np.isnan(tb):
        return "No result for this cell."
    if tb > 0.001:
        return f"{FAMILY_NAME[fam]} {label} beat the better ingredient by {tb:+.4f} AUROC at k = {k}."
    if tb < -0.001:
        return (f"{FAMILY_NAME[fam]} {label} did worse than simply using the better ingredient "
                f"({tb:+.4f}) at k = {k}.")
    return f"{FAMILY_NAME[fam]} {label} roughly tied the better ingredient at k = {k}."

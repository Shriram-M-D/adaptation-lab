"""Playground: pick a pair and k, compare every strategy, read the transfer-benefit badges."""
import concurrent.futures as cf
import time

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import (ARM_INFO, BLUE, FAMILY_ARMS, FAMILY_COLOR, FAMILY_NAME, INK2, MUTED, RED,
                        arm_value, base_layout, default_pair, get_cache, kept_pairs, name,
                        page_setup, takeaway_from_tb, tb_badge)

page_setup("Playground")
c = get_cache()
if c is None:
    st.stop()

kp = kept_pairs(c)
src0, tgt0 = default_pair(c)
st.session_state.setdefault("pg_source", src0)
st.session_state.setdefault("pg_target", tgt0)
st.session_state.setdefault("k", 32)

st.title("Playground")
top = st.columns([1.2, 1.2, 1.6, 1])
sources = [s for s in ["CA", "TX", "NY"] if s in set(kp.source)]
source = top[0].selectbox("Source (trained in)", sources, key="pg_source", format_func=name)
targets = sorted(kp[kp.source == source].target)
if st.session_state.pg_target not in targets:
    st.session_state.pg_target = targets[0]
target = top[1].selectbox("Target (deployed in)", targets, key="pg_target", format_func=name)
ks = sorted(int(k) for k in c["summary"][c["summary"].k > 0].k.unique())
k = top[2].select_slider("Target labels k", options=ks, key="k")
show_spread = top[3].toggle("Show 5-draw spread", value=True)
b = st.columns([1, 1, 4])


def _surprise():
    """Runs as an on_click callback, i.e. before the widgets are re-created, which is the only
    point where Streamlit allows changing a widget's session-state value."""
    cur = (st.session_state.pg_source, st.session_state.pg_target)
    others = kp[[(s, t) != cur for s, t in zip(kp.source, kp.target)]]
    r = others.sample(1, random_state=int(time.time() * 1000) % 100_000).iloc[0]
    st.session_state.pg_source, st.session_state.pg_target = r.source, r.target


b[0].button("🎲 Surprise me", on_click=_surprise, key="surprise")
live = b[1].button("▶ Run it live", help="Recompute this pair now with a fresh k-draw.")


# ---------------------------------------------------------------- live mode (D-2)
def _live(source, target, k, seed):
    from src.config import load_config
    from src.grid import SourceBundle, target_data
    from src.splits import draw_k
    from src import arms_lgb as G
    from src.metrics import auroc

    cfg = load_config()
    sb = SourceBundle(source, cfg)
    X, y, _, ts = target_data(sb, target, cfg)
    idx = draw_k(ts.pool, y, k, seed)
    Xk, yk, Xt, yt = X[idx], y[idx], X[ts.test], y[ts.test]
    out = {"G1": auroc(yt, G.arm_G1(sb.g1, Xt)), "G2": auroc(yt, G.arm_G2(Xk, yk, Xt, cfg)),
           "G3": auroc(yt, G.arm_G3(sb.Xs, sb.ys, Xk, yk, Xt, cfg)),
           "G4": auroc(yt, G.arm_G4(sb.Xs, sb.ys, Xk, yk, Xt, cfg)),
           "G5": auroc(yt, G.arm_G5(sb.g1, Xk, yk, Xt, cfg))}
    try:
        import torch
        if torch.cuda.is_available():
            from src import arms_tabpfn as T
            out["T2"] = auroc(yt, T.predict(Xk, yk, Xt, cfg))
            out["T3"] = auroc(yt, T.predict(np.vstack([sb.Xs, Xk]), np.concatenate([sb.ys, yk]), Xt, cfg))
    except Exception:
        pass
    return out


@st.cache_resource(show_spinner=False)
def _prewarm():
    """D-3: load TabPFN weights / CUDA and the source data once, in the background, so the first
    'Run it live' click fits inside the 20 s budget (cold start measured ~28 s, warm ~12 s)."""
    import threading

    def work():
        try:
            from src.config import load_config
            from src.data import load_state
            cfg = load_config()
            for s in ("CA", "TX", "NY"):
                load_state(s)
            import torch
            if torch.cuda.is_available():
                from src import arms_tabpfn as T
                X, y, _ = load_state("CA")
                T.predict(X[:200], y[:200], X[200:220], cfg)
        except Exception:
            pass  # live mode simply falls back to the cache

    t = threading.Thread(target=work, daemon=True)
    t.start()
    return t


_prewarm()

live_vals = {}
if live:
    seed = int(time.time()) % 100_000
    with st.spinner("Running live (cached fallback after 20 s)…"):
        ex = cf.ThreadPoolExecutor(max_workers=1)
        fut = ex.submit(_live, source, target, k, seed)
        try:
            live_vals = fut.result(timeout=20)
            st.success(f"Live run done (draw seed {seed}). Live values are shown as ◆ diamonds; "
                       "they differ slightly from the 5-draw average because it is one new draw.")
        except cf.TimeoutError:
            st.warning("Live run took longer than 20 s; showing cached results.")
        except Exception as e:
            st.warning(f"Live run unavailable here ({type(e).__name__}); showing cached results.")
        ex.shutdown(wait=False, cancel_futures=True)

# ---------------------------------------------------------------- charts
st.markdown(f"#### {name(source)} → {name(target)} · k = {k}")
tb = c["tb"]
if tb[(tb.source == source) & (tb.target == target) & (tb.k == k)].empty:
    st.info("This pair/k has no cached results yet. Pick another pair, or re-export the cache "
            "after the grid finishes (`python run.py analyze`).")
    st.stop()
left, right = st.columns([1.6, 1])
with left:
    for fam in ["tabpfn", "lgb"]:
        arms = FAMILY_ARMS[fam] + [("T-oracle" if fam == "tabpfn" else "G-oracle")]
        rows = []
        for arm in arms:
            m, sd = arm_value(c, source, target, arm, k)
            rows.append((arm, m, sd))
        a_src, a_tgt = rows[0][1], rows[1][1]
        bar = max(a_src, a_tgt)
        fig = go.Figure()
        labels = [f"{a} · {ARM_INFO[a][0]}" for a, _, _ in rows]
        colors = [MUTED if a in FAMILY_ARMS[fam][:2] or "oracle" in a else FAMILY_COLOR[fam]
                  for a, _, _ in rows]
        fig.add_trace(go.Scatter(
            x=[r[1] for r in rows], y=labels, mode="markers",
            marker=dict(size=15, color=colors, line=dict(width=2, color="#fcfcfb")),
            error_x=dict(array=[r[2] for r in rows], visible=show_spread, color=INK2, thickness=1.5),
            customdata=[ARM_INFO[a][1] for a, _, _ in rows], name="5-draw mean",
            hovertemplate="%{y}<br>AUROC %{x:.4f}<br>%{customdata}<extra></extra>"))
        lv = [(f"{a} · {ARM_INFO[a][0]}", live_vals[a]) for a in FAMILY_ARMS[fam] if a in live_vals]
        if lv:
            fig.add_trace(go.Scatter(x=[v for _, v in lv], y=[l for l, _ in lv], mode="markers",
                                     name="live draw", marker=dict(symbol="diamond", size=12,
                                                                   color=INK2),
                                     hovertemplate="live: %{x:.4f}<extra></extra>"))
        fig.add_vline(x=bar, line_dash="dash", line_color=INK2,
                      annotation_text="score to beat", annotation_position="top")
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(title="AUROC on target test set", tickformat=".4f", nticks=6)
        st.plotly_chart(base_layout(fig, height=330, title=f"{FAMILY_NAME[fam]}", showlegend=False),
                        use_container_width=True, config={"displayModeBar": False})

with right:
    st.markdown("#### Did mixing help?")
    st.markdown('<span class="muted">Transfer benefit = mixed score − the better of '
                '"source only" and "target only". Above zero = real transfer.</span>',
                unsafe_allow_html=True)
    sel = tb[(tb.source == source) & (tb.target == target) & (tb.k == k)]
    best = None
    for fam in ["tabpfn", "lgb"]:
        st.markdown(f"**{FAMILY_NAME[fam]}**")
        for arm in FAMILY_ARMS[fam][2:]:
            r = sel[sel.arm == arm]
            v = float(r.TB.iloc[0]) if len(r) else np.nan
            st.markdown(f"{arm} · {ARM_INFO[arm][0]} &nbsp; {tb_badge(v)}", unsafe_allow_html=True)
            if not np.isnan(v) and (best is None or v > best[0]):
                best = (v, fam, arm)
    # diverging TB bars
    fig = go.Figure()
    arms = [a for f in ["tabpfn", "lgb"] for a in FAMILY_ARMS[f][2:]]
    vals = [float(sel[sel.arm == a].TB.iloc[0]) if (sel.arm == a).any() else np.nan for a in arms]
    fig.add_trace(go.Bar(x=vals, y=[f"{a} {ARM_INFO[a][0]}" for a in arms], orientation="h",
                         marker=dict(color=[BLUE if v >= 0 else RED for v in vals],
                                     cornerradius=4),
                         text=[f"{v:+.4f}" for v in vals], textposition="outside",
                         cliponaxis=False,
                         hovertemplate="%{y}<br>TB %{x:+.4f}<extra></extra>"))
    fig.add_vline(x=0, line_color=INK2)
    fig.update_yaxes(autorange="reversed")
    lo, hi = np.nanmin(vals + [0.0]), np.nanmax(vals + [0.0])
    pad = max(hi - lo, 0.002) * 0.6  # room for the outside value labels on both sides
    fig.update_xaxes(title="transfer benefit (AUROC)", tickformat="+.3f", nticks=5,
                     range=[lo - pad, hi + pad])
    st.plotly_chart(base_layout(fig, height=330, showlegend=False),
                    use_container_width=True, config={"displayModeBar": False})
    if best:
        st.info(takeaway_from_tb(best[0], best[1], best[2], k) + " (best strategy for this pair)")

with st.expander("What do the strategies do?"):
    st.dataframe(pd.DataFrame([{"arm": a, "name": n, "what it does": d}
                               for a, (n, d) in ARM_INFO.items()]), hide_index=True,
                 use_container_width=True)
st.download_button("Download this pair's numbers (CSV)",
                   sel.to_csv(index=False).encode(), file_name=f"{source}_{target}_k{k}.csv")

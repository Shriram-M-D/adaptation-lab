"""Adaptation Lab: landing page ("The Story"). Run with `python run.py app`."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import (BLUE, FAMILY_ARMS, FAMILY_COLOR, FAMILY_NAME, MUTED, ORANGE, finding,
                        AQUA, base_layout, default_pair, get_cache, kept_pairs, name, page_setup,
                        arm_value, stamp_check, tile_map)

page_setup("The Story")
c = get_cache()
if c is None:
    st.stop()
stamp_check(c)

st.title("A model moves to a new state. You can label 32 people. What do you do?")
st.markdown(
    "We trained income models on census data from one US state and deployed them in another. "
    "We then gave them a handful of labelled people from the new state and tested every cheap way "
    "to use them, for a **tabular foundation model (TabPFN)** and for **boosted trees (LightGBM)**.")

# ---------------------------------------------------------------- beat 1
st.header("1 · Moving states hurts")
src_default, tgt_default = default_pair(c)
col_a, col_b = st.columns([1, 3])
with col_a:
    srcs = sorted(c["gaps"].source.unique(), key=lambda s: ["CA", "TX", "NY"].index(s))
    source = st.radio("Trained in", srcs, index=srcs.index(src_default),
                      format_func=name, key="story_source")
    fam = st.radio("Model", ["lgb", "tabpfn"], format_func=lambda f: FAMILY_NAME[f],
                   key="story_family")
gaps = c["gaps"][(c["gaps"].source == source) & (~c["gaps"].is_nc)]
vals = dict(zip(gaps.target, gaps[f"gap_{fam}"]))
with col_b:
    st.plotly_chart(tile_map(vals, f"AUROC lost when a {name(source)} {FAMILY_NAME[fam]} model "
                                   f"is used elsewhere (red = bigger drop)",
                             highlight=source, colorbar_title="drop"),
                    use_container_width=True, config={"displayModeBar": False})
worst = gaps.sort_values(f"gap_{fam}", ascending=False).iloc[0]
st.markdown(f"Largest drop among the randomly drawn targets: **{name(worst.target)}**, "
            f"{worst[f'gap_{fam}']:.3f} AUROC. Outlined tile = source state. "
            "Faded tiles were not drawn as targets.")

# ---------------------------------------------------------------- beat 2
st.header("2 · A few target labels help, but how much depends on how you use them")
kp = kept_pairs(c)
opts = [f"{r.source}→{r.target}" for r in kp.itertuples()]
pair = st.selectbox("Pair", opts, index=opts.index(f"{src_default}→{tgt_default}"),
                    format_func=lambda p: f"{name(p.split('→')[0])} → {name(p.split('→')[1])}")
ps, pt = pair.split("→")
ks = sorted(c["summary"][c["summary"].k > 0].k.unique())
cols = st.columns(2)
for col, fam in zip(cols, ["tabpfn", "lgb"]):
    arms = FAMILY_ARMS[fam]
    fig = go.Figure()
    a_src, _ = arm_value(c, ps, pt, arms[0], 0)
    fig.add_hline(y=a_src, line_dash="dash", line_color=MUTED,
                  annotation_text="source only", annotation_position="top left")
    for arm, color, dash in [(arms[1], MUTED, "dot"), (arms[2], FAMILY_COLOR[fam], "solid"),
                             (arms[3], AQUA, "solid")]:
        ys = [arm_value(c, ps, pt, arm, k)[0] for k in ks]
        label = {"T2": "target only", "G2": "target only", "T3": "naive pool",
                 "G3": "balanced weights", "T4": "pool + domain flag",
                 "G4": "weights + domain flag"}[arm]
        fig.add_trace(go.Scatter(x=ks, y=ys, mode="lines+markers", name=label,
                                 line=dict(color=color, width=2.5, dash=dash),
                                 marker=dict(size=10, line=dict(width=2, color="#fcfcfb")),
                                 hovertemplate=f"{label}<br>k=%{{x}}<br>AUROC %{{y:.4f}}<extra></extra>"))
    fig.update_xaxes(type="log", tickvals=ks, title="target labels k")
    fig.update_yaxes(title="AUROC on the target state", tickformat=".3f")
    col.plotly_chart(base_layout(fig, title=FAMILY_NAME[fam], height=400),
                     use_container_width=True, config={"displayModeBar": False})

# ---------------------------------------------------------------- beat 3
st.header("3 · The punchline")
v = c["verdicts"]
plain = {
    "H1": ("Just appending target rows to TabPFN's context", "doesn't transfer by itself"),
    "H2": ("Adding a 'which state' column to TabPFN", "beats plain appending"),
    "H3": ("LightGBM with balanced weights", "transfers, and beats TabPFN naive pooling"),
    "H4": ("Zero-label prior correction", "helps more when the class balance shifted more"),
}
cols = st.columns(4)
for col, h in zip(cols, ["H1", "H2", "H3", "H4"]):
    verdict = v[h]["verdict"]
    icon = "✅" if verdict == "supported" else "✖"
    col.markdown(f'<div class="card"><b>{h}</b> · {icon} prediction <b>{verdict}</b><br>'
                 f'<span class="muted">We predicted: {plain[h][0]} {plain[h][1]}.</span>'
                 f'<hr style="margin:.5rem 0">{finding(h, v)}</div>',
                 unsafe_allow_html=True)
st.caption(f"{v['n_target_states']} target states, {v['pair_filter']['n_kept']} of "
           f"{v['pair_filter']['n_drawn']} drawn pairs kept by the pre-registered gap filter. "
           "Hypotheses were written down before the experiment ran. Details on the Scoreboard.")
if st.button("Open the playground ▶", type="primary"):
    st.switch_page("pages/1_Playground.py")

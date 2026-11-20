"""Scoreboard: the pre-registered hypotheses, verdicts, effect sizes with CIs, sign counts."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import (AQUA, ARM_INFO, BLUE, FAMILY_NAME, MUTED, ORANGE, base_layout, finding,
                        get_cache, page_setup)

page_setup("Scoreboard")
c = get_cache()
if c is None:
    st.stop()
v = c["verdicts"]

st.title("Scoreboard: what held and what didn't")
st.info("Hypotheses, metrics, filter threshold and tests were **pre-registered before the "
        "experiment ran**. Null and negative results are shown with the same prominence.")

pf = v["pair_filter"]
m = st.columns(4)
m[0].metric("Target states (unit of analysis)", v["n_target_states"])
m[1].metric("Pairs kept / drawn", f"{pf['n_kept']} / {pf['n_drawn']}")
m[2].metric("Gap filter δ (AUROC)", f"{pf['delta_used']}")
m[3].metric("Negative control: largest TB > 0", f"{c['nc'].TB.max():+.4f}",
            help="Target = held-out source rows, so any real positive transfer would signal "
                 "leakage. Negative values (up to {:.3f}) come from LightGBM overfitting heavily "
                 "weighted k rows.".format(c['nc'].TB.min()))


def card(h, title, body):
    verdict = v[h]["verdict"]
    icon = "✅ prediction supported" if verdict == "supported" else "✖ prediction rejected"
    st.markdown(f'<div class="card"><h4 style="margin:0">{h} · {icon}</h4>'
                f'<div class="muted" style="margin:.3rem 0 .6rem">Prediction: {title}</div>'
                f'<b>What we found:</b> {finding(h, v)}<br><br>'
                f'<span class="muted">{body}</span></div>',
                unsafe_allow_html=True)


def fmt_ci(ci):
    return f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"


c1, c2 = st.columns(2)
with c1:
    body = "".join(f"k = {k}: median TB {d['median_TB']:+.4f}, 95% CI {fmt_ci(d['ci'])}, "
                   f"{d['signs']}<br>" for k, d in v["H1"]["per_k"].items())
    card("H1", "Naive TabPFN pooling (T3) gives no positive transfer at k ≤ 128 "
               "(rejected if the CI of the median TB is entirely above 0).", body)
    body = "".join(f"k = {k}: median TB gain {d['median_diff']:+.4f}, Holm p = {d['p_holm']:.3g}<br>"
                   for k, d in v["H2"]["per_k"].items())
    card("H2", "A domain-indicator column (T4) raises TB over naive pooling (T3) "
               "(Wilcoxon, Holm-corrected across k).", body)
with c2:
    body = "".join(f"k = {k}: G3 median TB {d['median_TB_G3']:+.4f}, CI {fmt_ci(d['ci'])}, "
                   f"{d['signs']}; vs T3 {d['median_diff_vs_T3']:+.4f}, Holm p = {d['p_holm']:.3g}<br>"
                   for k, d in v["H3"]["per_k"].items())
    card("H3", "LightGBM balanced weighting (G3) achieves TB > 0 at k ≥ 128 and beats T3.", body)
    body = "".join(f"{FAMILY_NAME[f]}: ρ = {d['rho_logloss']:+.2f}, CI {fmt_ci(d['ci_logloss'])}; "
                   f"median log-loss reduction {d['median_logloss_reduction']:+.4f}; "
                   f"max AUROC change {d['max_auroc_change']:.1e}<br>"
                   for f, d in v["H4"]["per_family"].items())
    card("H4", "Zero-label prior correction: log-loss reduction grows with the class-balance "
               "shift |Δπ|, and AUROC is unchanged.", body)

d1 = v.get("D1", {})
if d1:
    st.caption("D1 (descriptive, not a claim): TabPFN target-only minus LightGBM target-only AUROC: "
               + "; ".join(f"k = {k}: {d['median_T2_minus_G2']:+.4f} (TabPFN better in "
                           f"{d['T2_better_in']})" for k, d in d1.items()))

# ---------------------------------------------------------------- interactive Fig 1 / 2
st.header("Transfer benefit and adaptation gain across all target states")
metric = st.radio("Show", ["TB", "AG"], horizontal=True,
                  format_func=lambda x: {"TB": "Transfer benefit (vs better ingredient)",
                                         "AG": "Adaptation gain (vs source only)"}[x])
tb = c["tb"]
real = tb[~tb.is_nc]
st_level = real.groupby(["family", "arm", "k", "target"], as_index=False)[metric].mean()
cols = st.columns(2)
for col, fam in zip(cols, ["tabpfn", "lgb"]):
    fig = go.Figure()
    for color, arm in zip([BLUE, ORANGE, AQUA], sorted(st_level[st_level.family == fam].arm.unique())):
        g = st_level[st_level.arm == arm]
        ks = sorted(g.k.unique())
        meds = [g[g.k == k][metric].median() for k in ks]
        if metric == "TB":
            mt = c["main"][c["main"].arm == arm].set_index("k")
            lo, hi = [mt.loc[k, "ci_lo"] for k in ks], [mt.loc[k, "ci_hi"] for k in ks]
            fig.add_trace(go.Scatter(x=ks + ks[::-1], y=hi + lo[::-1], fill="toself",
                                     fillcolor=color, opacity=0.15, line=dict(width=0),
                                     hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=ks, y=meds, mode="lines+markers", name=f"{arm} {ARM_INFO[arm][0]}",
                                 line=dict(color=color, width=2.5),
                                 marker=dict(size=10, line=dict(width=2, color="#fcfcfb")),
                                 hovertemplate=f"{arm}<br>k=%{{x}}<br>median %{{y:+.4f}}<extra></extra>"))
    fig.add_hline(y=0, line_color=MUTED)
    fig.update_xaxes(type="log", tickvals=[32, 128, 512], title="target labels k")
    fig.update_yaxes(title=f"median {metric} (AUROC)", tickformat="+.3f")
    col.plotly_chart(base_layout(fig, height=420, title=FAMILY_NAME[fam]),
                     use_container_width=True, config={"displayModeBar": False})

st.subheader("Main results table")
show = c["main"].copy()
show["95% CI"] = show.apply(lambda r: f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]", axis=1)
show["TB > 0"] = show.apply(lambda r: f"{r.n_pos} of {r.n}", axis=1)
show["strategy"] = show.arm.map(lambda a: f"{a} {ARM_INFO[a][0]}")
st.dataframe(show[["family", "strategy", "k", "median", "95% CI", "TB > 0", "median_AG"]]
             .rename(columns={"median": "median TB", "median_AG": "median AG"}),
             hide_index=True, use_container_width=True)

st.subheader("By source state")
tabs = st.tabs(["CA", "TX", "NY"])
ps = c["per_source"]
for tab, s in zip(tabs, ["CA", "TX", "NY"]):
    d = ps[ps.source == s].copy()
    d["TB > 0"] = d.n_pos.astype(str) + " of " + d.n.astype(str)
    tab.dataframe(d[["family", "arm", "k", "median_TB", "TB > 0"]], hide_index=True,
                  use_container_width=True)

with st.expander("Negative control (target = held-out source rows): every TB should be ≈ 0"):
    st.dataframe(c["nc"], hide_index=True, use_container_width=True)
with st.expander("Limitations"):
    st.markdown("""
1. One data family (US census, ACS 2018) and binary classification only.
2. One TabPFN version; newer TFMs with larger contexts may behave differently.
3. Source context capped at 8,000 rows for both families.
4. Ordinal encoding of high-cardinality categoricals may favour one family.
5. State-to-state shifts are modest; large shifts (e.g. cross-hospital) may differ.
6. Tuning-free strategies only; tuned methods may do better.
7. SEX and RAC1P are used as features for comparability; no fairness claims are made.
""")
st.download_button("Download main table (CSV)", c["main"].to_csv(index=False).encode(),
                   file_name="main_table.csv")

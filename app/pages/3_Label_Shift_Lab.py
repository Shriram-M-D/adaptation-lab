"""Label-Shift Lab: zero-label EM prior correction (H4) and the AUROC-invariance check (S1)."""
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import (BLUE, CACHE, FAMILY_NAME, INK2, MUTED, ORANGE, base_layout, get_cache,
                        name, page_setup)

page_setup("Label-Shift Lab")
c = get_cache()
if c is None:
    st.stop()

st.title("Label-Shift Lab: a fix that needs zero labels")
st.markdown(
    "States differ in how many people earn over $50k. If only that **share** changed, we can "
    "re-balance a model's probabilities using *unlabelled* target data (EM, Saerens et al. 2002). "
    "It reshapes the probabilities but can never reorder people, so **AUROC must not change**.")

ls = c["label_shift"]
fam = st.radio("Model", ["tabpfn", "lgb"], format_func=lambda f: FAMILY_NAME[f], horizontal=True)
g = ls[ls.family == fam]
h4 = c["verdicts"]["H4"]["per_family"][fam]

left, right = st.columns([1.3, 1])
with left:
    fig = go.Figure(go.Scatter(
        x=g.abs_dpi, y=g.logloss_reduction, mode="markers",
        marker=dict(size=12, color=BLUE if fam == "tabpfn" else ORANGE,
                    line=dict(width=2, color="#fcfcfb")),
        customdata=np.stack([g.source, g.target, g.pi_src, g.pi_tgt, g.pi_est], axis=1),
        hovertemplate="%{customdata[0]} → %{customdata[1]}<br>|Δπ| %{x:.3f}<br>"
                      "log-loss reduction %{y:+.4f}<br>π source %{customdata[2]:.3f}, "
                      "π target %{customdata[3]:.3f}, EM estimate %{customdata[4]:.3f}<extra></extra>"))
    fig.add_hline(y=0, line_color=MUTED)
    fig.update_xaxes(title="class-balance shift |π target − π source|")
    fig.update_yaxes(title="log-loss reduction (higher = better)", tickformat="+.3f")
    st.plotly_chart(base_layout(fig, height=430, title=(
        f"One dot per pair · Spearman ρ = {h4['rho_logloss']:+.2f} "
        f"[{h4['ci_logloss'][0]:+.2f}, {h4['ci_logloss'][1]:+.2f}]")),
        use_container_width=True, config={"displayModeBar": False})
    st.markdown(f"Correction lowered log-loss in **{h4['share_pairs_improved']:.0%}** of pairs. "
                f"H4 verdict: **{c['verdicts']['H4']['verdict']}**.")

with right:
    opts = [f"{r.source}→{r.target}" for r in g.itertuples()]
    pair = st.selectbox("Inspect a pair", opts,
                        format_func=lambda p: f"{name(p.split('→')[0])} → {name(p.split('→')[1])}")
    s, t = pair.split("→")
    f = CACHE / "predictions_sample" / f"{s}_{t}_k0.npz"
    arm = "T1" if fam == "tabpfn" else "G1"
    if f.exists():
        with np.load(f) as z:  # NpzFile keeps the file open until closed
            z = {key: z[key] for key in z.files}
        y, before, after = z["y"], z[arm], z[f"P0-{arm}"]
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=before, name="before", nbinsx=25, marker_color=MUTED,
                                   opacity=0.75))
        fig.add_trace(go.Histogram(x=after, name="after correction", nbinsx=25,
                                   marker_color=BLUE if fam == "tabpfn" else ORANGE, opacity=0.75))
        fig.update_layout(barmode="overlay")
        fig.update_xaxes(title=None)
        st.plotly_chart(base_layout(fig, height=360, title="Predicted P(income > $50k) for 300 people"),
                        use_container_width=True, config={"displayModeBar": False})
        from sklearn.metrics import roc_auc_score
        a0, a1 = roc_auc_score(y, before), roc_auc_score(y, after)
        ok = abs(a0 - a1) < 1e-12
        st.markdown(f"AUROC before **{a0:.6f}** · after **{a1:.6f}** · "
                    f"{'✅ unchanged (as theory says)' if ok else '⚠️ changed: bug!'}")
        r = g[(g.source == s) & (g.target == t)].iloc[0]
        st.markdown(f"π source **{r.pi_src:.3f}** → true π target **{r.pi_tgt:.3f}**, EM estimate "
                    f"from unlabelled rows **{r.pi_est:.3f}**  \nLog-loss {r.logloss_before:.4f} → "
                    f"{r.logloss_after:.4f} · Brier {r.brier_before:.4f} → {r.brier_after:.4f} · "
                    f"Accuracy {r.acc_before:.3f} → {r.acc_after:.3f}")
        if abs(r.pi_est - r.pi_tgt) > abs(r.pi_src - r.pi_tgt):
            st.warning("Here EM's estimate moved *away* from the true share. EM assumes only the "
                       "share of high earners changed (P(x|y) fixed); when the income–feature "
                       "relationship itself shifts between states, that assumption breaks and the "
                       "correction can make probabilities worse.")
    else:
        st.info("No prediction sample cached for this pair.")

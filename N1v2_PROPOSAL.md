# Adaptation or Just Sample Efficiency?
### How tabular foundation models and boosted trees use a few target-domain labels under natural distribution shift

*Research proposal: 3-person undergraduate team, 14 days, Colab-level compute*
*Version: N1 v2 (2026-09-27). The critique and history behind this design are in `ANALYSIS.md`.*

---

## Contents

1. [One-paragraph summary](#1-one-paragraph-summary)
2. [Background you need](#2-background-you-need)
3. [What is already known (and what isn't)](#3-what-is-already-known-and-what-isnt)
4. [The research gap](#4-the-research-gap)
5. [Research questions and hypotheses](#5-research-questions-and-hypotheses)
6. [Key idea: measuring *transfer*, not just *accuracy*](#6-key-idea-measuring-transfer-not-just-accuracy)
7. [Data](#7-data)
8. [Models and experimental arms](#8-models-and-experimental-arms)
9. [Metrics and estimands](#9-metrics-and-estimands)
10. [Statistical analysis](#10-statistical-analysis)
11. [Sanity checks and negative controls](#11-sanity-checks-and-negative-controls)
12. [Implementation guide (with code sketches)](#12-implementation-guide-with-code-sketches)
13. [Compute budget](#13-compute-budget)
14. [What results would mean](#14-what-results-would-mean)
15. [Risks and mitigations](#15-risks-and-mitigations)
16. [Limitations](#16-limitations)
17. [14-day plan and roles](#17-14-day-plan-and-roles)
18. [Deliverables](#18-deliverables)
19. [Possible extensions](#19-possible-extensions)
20. [Glossary](#20-glossary)
21. [References](#21-references)

---

## 1. One-paragraph summary

A model trained on data from one place (the **source**, e.g. California) usually gets worse when deployed somewhere else (the **target**, e.g. Ohio). In practice, a new deployment site can often label a *handful* of its own examples. This project asks what is the best cheap way to use those few target labels, and whether **tabular foundation models** (TFMs, such as TabPFN) are genuinely better at combining source and target data than **gradient-boosted trees** (LightGBM). They might instead just look better because they are known to be strong on small datasets. We use US census data (ACS Income), treat about 30 state-to-state moves as natural distribution shifts, add k ∈ {32, 128, 512} target labels using several tuning-free strategies, and measure a **transfer benefit**: how much better "source + target" does than the better of "source only" and "target only". We also test whether a simple **label-shift correction**, which needs no target labels at all, fixes part of the problem.

---

## 2. Background you need

### 2.1 Distribution shift

A model learns from data drawn from a **source distribution** P_s(x, y) and is used on a **target distribution** P_t(x, y). When P_s ≠ P_t, performance usually drops. There are three useful kinds of shift:

| Shift type | What changes | Example in census data | Can labeled target data fix it? |
|---|---|---|---|
| **Covariate shift** | P(x) changes, P(y∣x) stays the same | Ohio has more manufacturing workers than California | Partly. The model may already be right where it is used. |
| **Label shift** | P(y) changes, P(x∣y) stays the same | The fraction earning >$50k differs between states | Yes, and even **unlabeled** data can fix it (§2.4) |
| **Concept shift** (Y∣X shift) | P(y∣x) changes | The same job and education earn different incomes in different states (cost of living) | Only with **labeled** target data |

**[Recent finding]** Liu et al. (NeurIPS 2023, "WhyShift") found that on natural tabular shifts, including ACS Income across states, **Y∣X shift is the dominant type**. That is why labeled target rows are the principled remedy, and why this project is worth doing.

### 2.2 Gradient-boosted decision trees (GBDT)

GBDTs (XGBoost, LightGBM, CatBoost) build many small decision trees one after another, each correcting the previous ones' errors. They are the standard strong baseline for tabular data (Grinsztajn et al., NeurIPS 2022). To use new data, you **retrain**, or continue boosting from an existing model.

### 2.3 Tabular foundation models (TFMs) and in-context learning

A **TFM** such as **TabPFN** (Hollmann et al., *Nature* 2025) is a transformer pretrained on millions of *synthetic* tabular datasets. At use time it **does not train on your data**. You hand it the whole labeled training set as a **context**, together with the test rows, and a single forward pass outputs predictions. This is **in-context learning (ICL)**.

Consequences that matter here:
- "Fitting" TabPFN is just storing the context. Adding k target rows means **editing the context**, with no retraining.
- The context size is limited (around 10k rows for TabPFN v2, more for later versions), so you cannot give it all 190k California rows.
- TabPFN treats context rows as **exchangeable**. It does not know which rows came from the source and which from the target unless you tell it, for example with a column that marks the domain.
- **[Established]** TFMs are extremely strong on **small** datasets (≲10k rows), often beating tuned GBDTs.

### 2.4 Label-shift correction (needs zero target labels)

If only the class balance changed (label shift), you can correct a classifier's probabilities using **unlabeled** target data. The classic method is the EM algorithm of **Saerens et al. (2002)**:

1. Start with the target prior estimate π_t = π_s, the source class frequencies.
2. Reweight each predicted probability: p_t(y∣x) ∝ p_s(y∣x) · π_t(y) / π_s(y).
3. Re-estimate π_t(y) = the average of p_t(y∣x) over the target rows.
4. Repeat until it converges.

⚠️ **Important subtlety.** For binary classification, this correction is a **monotone** transform of the predicted probability, so it **never changes the ranking of examples, and therefore never changes AUROC**. It *does* change log-loss, Brier score, calibration, and accuracy at a fixed threshold. We use this fact as a bug check (§11).

---

## 3. What is already known (and what isn't)

| Paper | What it showed | What it leaves open |
|---|---|---|
| **Hollmann et al., *Nature* 2025** (TabPFN) | TFMs beat tuned baselines on datasets ≤10k rows | Behaviour under distribution shift |
| **Gardner et al., NeurIPS 2023** (TableShift) | 15 natural-shift tasks; in-distribution and out-of-distribution accuracy are linearly related; the shift gap correlates with **label shift** | Did not test label-shift correction on those shifts; no TFMs |
| **Liu et al., NeurIPS 2023** (WhyShift) | Y∣X shift dominates natural tabular shifts | No few-shot adaptation study |
| **Cheng et al., arXiv 2505.16226 (2025)** | TabPFN v2 is good for small, covariate-shifted tasks; trees are better generally in "open environments" | No few-shot target-label study |
| **Purucker et al., arXiv 2606.30410 (Jun 2026)**, "Beyond IID" | 11 models, 142 datasets: TFMs win on small IID data but lose on non-IID data | No adaptation strategies |
| **Loza et al., arXiv 2607.26000 (Jul 2026)** | 9 TFMs on 3 TableShift datasets: *all* degrade under shift (gaps of 0.003–0.060) | **Stated future work: mitigation strategies** and more datasets |
| **Brima et al., arXiv 2605.26589 (May 2026)** | Childhood anemia across 16 countries: TabPFN beats LR/XGB/LightGBM in few-shot, low-data (<200) regimes | One domain; does not separate small-n efficiency from transfer; no comparison of adaptation strategies (as far as the abstract shows) |
| **Lin & Li, arXiv 2607.04809 (Jul 2026)**, TL-ANDI | Naively pooling source and target data in a TFM context can cause **negative transfer**; proposes an optimal-transport-based source-selection method | 2 real datasets; no GBDT baselines; no learning curve over k |
| **Lee, arXiv 2605.04363 (May 2026)**, DistPFN | Label-shift posterior correction for TabPFN | Evaluated on **synthetic** label shift only |
| **Thomas et al., NeurIPS 2024** (LoCalPFN) | Retrieving nearest neighbours into the TabPFN context helps | Not about domain shift |

---

## 4. The research gap

> **Nobody has separated a TFM's small-sample efficiency from genuine source→target transfer, or compared cheap, tuning-free adaptation strategies across TFMs and GBDTs on many natural shifts.**

Concretely:
1. **The confound.** If TabPFN beats LightGBM when given 32 target rows, is that because it *combines* source and target knowledge well, or just because it is good at 32-row datasets? Existing work (e.g., Brima et al.) does not separate the two.
2. **The strategy question.** TL-ANDI shows naive pooling can hurt, but uses a fairly complex fix. Do trivially cheap fixes work, such as a domain-indicator column, shrinking the source share, or GBDT sample weighting?
3. **Label shift on natural data.** DistPFN tested label-shift correction on synthetic shifts, and TableShift found label shift correlates with the gap. Nobody tested whether correction actually closes the gap on natural shifts, measured with the right metric (log-loss, not AUROC).

**Honest novelty assessment.** This is a **novel empirical study with a careful estimand**, not a new method. The area moves fast, so **re-search arXiv on Day 1** (see §17).

---

## 5. Research questions and hypotheses

### Research questions
- **RQ1 (transfer vs efficiency):** When k target labels are added to source data, does each model family achieve **positive transfer**, meaning "source + target" beats both "source only" and "target only"?
- **RQ2 (cheap strategies):** Which tuning-free strategy produces positive transfer for each family?
- **RQ3 (label shift, zero labels):** How much of the unlabeled target's **loss** gap does prior correction remove, and does that scale with how much the class balance shifted?

### Hypotheses (pre-registered on Day 3, falsifiable)

| ID | Hypothesis | Rejected if… |
|---|---|---|
| **H1** | Naive TFM pooling (source + k target rows in context, arm T3) gives **median TB ≤ 0** at k ≤ 128 | The bootstrap 95% CI of the median TB lies entirely **above** 0 |
| **H2** | Adding a **domain-indicator column** to the TFM context (T4) increases TB compared with naive pooling (T3) | Wilcoxon T4 vs T3 is not significant after Holm correction, **or** the median difference is negative |
| **H3** | LightGBM with **balanced weighting** (G3) achieves **TB > 0** at k ≥ 128 and has higher TB than naive TFM pooling (T3) | G3's TB CI includes 0, **or** G3's TB ≤ T3's TB |
| **H4** | At k = 0, EM prior correction reduces **log-loss/Brier** by an amount that correlates positively with the measured label-prior shift \|Δπ\|, and leaves AUROC unchanged | The Spearman ρ bootstrap CI includes 0 |
| *D1 (descriptive)* | TFM beats GBDT in the **target-only** arm at small k | *Not a claim.* It replicates known small-n superiority and anchors the confound |

These hypotheses are *my predictions*, not established facts. Any of them failing is a legitimate, reportable result.

---

## 6. Key idea: measuring *transfer*, not just *accuracy*

Suppose, for one source→target pair and one k, you measure the AUROC of each arm:

```
source-only                 : A_src
target-only (k rows)        : A_tgt(k)
source + target (strategy)  : A_pool(k)
```

Two natural quantities:

**Adaptation gain** (how much the target rows helped compared with doing nothing):

```
AG(k) = A_pool(k) − A_src
```

**Transfer benefit** (did combining actually beat the better of the two ingredients?):

```
TB(k) = A_pool(k) − max( A_src , A_tgt(k) )
```

Interpretation:
- **TB > 0:** real transfer. Source and target information are *combined* usefully.
- **TB ≈ 0:** the combination is no better than just picking the better ingredient.
- **TB < 0:** **negative transfer.** Mixing hurts.

Why this matters: a TFM might have a large AG simply because its target-only model is already good (A_tgt is high at small k). TB removes that effect, because it compares against the TFM's own target-only result. **TB is always computed within one model family.** TabPFN's TB uses TabPFN's own A_src and A_tgt, and LightGBM's TB uses LightGBM's.

---

## 7. Data

### 7.1 Dataset: folktables ACS Income

- Source: US Census American Community Survey (ACS) PUMS data, via the `folktables` package (Ding, Hardt, Miller & Schmidt, NeurIPS 2021, "Retiring Adult").
- **Task:** predict whether a working adult's yearly income is > $50,000 (binary).
- **Features (10):**

  | Code | Meaning | Type |
  |---|---|---|
  | AGEP | Age | numeric |
  | COW | Class of worker | categorical |
  | SCHL | Education level | ordinal |
  | MAR | Marital status | categorical |
  | OCCP | Occupation | high-cardinality categorical |
  | POBP | Place of birth | high-cardinality categorical |
  | RELP | Relationship | categorical |
  | WKHP | Hours worked per week | numeric |
  | SEX | Sex | binary |
  | RAC1P | Race | categorical |

- **Year:** 2018, 1-year survey (folktables covers 2014–2018).
- **Why this dataset:** it is free, needs no credentials, has natural shifts between states, has 50 states (so many shift pairs), and is the same data family used by WhyShift, which makes results comparable.

> **Ethics note.** SEX and RAC1P are protected attributes. We use the standard folktables feature set for comparability, do **not** make fairness claims, and state this in the report. Removing them is a sensitivity analysis you can mention as future work.

### 7.2 Encoding (pre-registered)

- **Primary analysis:** all features as **ordinal integer codes**, identical for both model families. This makes the comparison about the model, not the preprocessing.
- **Sensitivity check (optional):** LightGBM with native categorical handling for OCCP/POBP/COW/MAR/RELP/RAC1P.

### 7.3 Shift pairs

- **Sources:** California (CA), Texas (TX), New York (NY), three large and different states.
- **Targets:** for each source, a **seeded random draw** of 10 states from those with ≥ 5,000 rows, excluding the source. That gives about 30 pairs.
  - Targets are chosen randomly, *not* because they look interesting. Choosing by looking at results would be circular.

### 7.4 Splits for each pair

```
SOURCE state
  ├── src_train  : N_src = 8,000 rows   (context for TabPFN / training set for LightGBM)
  └── src_val    : 2,000 rows           (fix LightGBM defaults; in-distribution reference)

TARGET state (disjoint row sets, asserted by row ID)
  ├── tgt_pool   : rows that k-shot samples are drawn from (≥ 1,000 rows)
  ├── tgt_filter : 1,000 rows  (only used to decide whether the pair has a real gap, §7.5)
  ├── tgt_test   : ≥ 2,000 rows (ALL reported numbers come from here)
  └── tgt_oracle : remaining rows, up to 8,000 (train a target-only "oracle" = best-case reference)
```

### 7.5 Pair filter (pre-registered)

Some state pairs barely differ, so there is nothing to adapt to. Before looking at test results:
- Compute the **source-only gap** on `tgt_filter`: gap = AUROC(src model on src_val) − AUROC(src model on tgt_filter).
- **Keep the pair only if gap ≥ δ = 0.01 AUROC** (for at least one family).
- Report how many of the ~30 pairs survive. If fewer than 12 survive, lower δ to 0.005 and **say so in the report**.

---

## 8. Models and experimental arms

### 8.1 Models

- **TabPFN:** pin one exact package version (e.g., TabPFN v2) and record its license. Newer versions (2.5+) carry non-commercial terms; research use is fine, but **check the license text** and cite it. Default settings, never tuned on target data.
- **LightGBM:** one fixed configuration chosen **once** on `src_val` (e.g., a small grid over `num_leaves` and `learning_rate` on the CA source only), then frozen for every pair.

### 8.2 Arms

k ∈ {32, 128, 512}. Each k-sample is drawn 5 times with different seeds.

| ID | Family | What the model sees | Purpose |
|---|---|---|---|
| **T1** | TabPFN | Context = `src_train` (8k) | Source-only baseline |
| **T2** | TabPFN | Context = k target rows only | Target-only; the sample-efficiency reference |
| **T3** | TabPFN | Context = 8k source + k target (naive pool) | **H1**: does naive pooling transfer? |
| **T4** | TabPFN | T3 + extra column `is_target` ∈ {0, 1} (test rows get 1) | **H2**: can a domain flag let attention separate domains? |
| **T5** | TabPFN | Context = 4k source + k target | Cheap rebalancing: shrink the source share (fixed ratio, not tuned) |
| **G1** | LightGBM | Train on `src_train` (8k) | Source-only baseline |
| **G2** | LightGBM | Train on k target rows | Target-only |
| **G3** | LightGBM | Source + target, **balanced weights** (each target row weight = N_src / k, so both domains carry equal total weight) | **H3**: classic importance weighting with a fixed rule |
| **G4** | LightGBM | G3 + `is_target` feature | Domain-indicator for GBDT ("EasyAdapt-lite", after Daumé 2007) |
| **G5** | LightGBM | Continue boosting G1 on k target rows (`init_model`, 50 extra rounds, fixed) | Classic fine-tuning |
| **P0** | Both | T1 / G1 predictions + EM prior correction using **unlabeled** `tgt_test` features | **H4**, k = 0 |
| **NC** | Both | Pseudo-target = held-out *source* rows | Negative control (§11) |

**Why these arms and not others:**
- Every arm is **tuning-free**. With k = 32 labels you cannot validate a hyperparameter, and tuning on the test set is cheating.
- An "oracle-tuned" version (the best weight from {1, 10, 100} chosen on `tgt_test`) may be reported, **clearly labelled as an optimistic upper bound**, never as a result.
- Duplicating target rows in the TFM context was dropped. It is out of TabPFN's pretraining distribution, so its effects are hard to interpret.

### 8.3 Optional arms (only if time allows, in this order)

1. LightGBM on **all** source rows: "what a practitioner would do."
2. **TabICL** on T1–T4, to check that the findings aren't TabPFN-specific.
3. Retrieval context (LoCalPFN-style): the 8k source rows *nearest* to the target rows, instead of a random 8k.

---

## 9. Metrics and estimands

| Metric | Why | Used for |
|---|---|---|
| **AUROC** | Ranking quality; threshold-free; standard in the shift literature | Primary for H1–H3 |
| **Log-loss** | Sensitive to probability quality, so it detects label-shift correction | Primary for H4 |
| **Brier score** | Bounded, robust version of probability quality | H4 (co-primary), all arms |
| **ECE (15 bins)** | Calibration; noisy, so reported descriptively only | Secondary |
| **Accuracy at 0.5** | Intuitive; affected by prior correction | Secondary |

**Estimands** (all computed on `tgt_test`, within one family):
- `AG(k) = A_pool(k) − A_src`
- `TB(k) = A_pool(k) − max(A_src, A_tgt(k))`
- `oracle_gap = A_oracle − A_src` (how much room there was to improve), for context only.

**Use absolute differences, not ratios.** "Fraction of gap closed" divides by a gap that can be close to zero, which gives unstable numbers.

---

## 10. Statistical analysis

### 10.1 Unit of analysis

- For each (pair, arm, k), average the metric over the **5 draws**.
- The unit for tests is the **target state**. If a target state appears under two sources, average them, or report per source (both are acceptable; pre-register one choice).

Why: pairs sharing a source or target are **not independent**. Treating 30 pairs × 5 draws = 150 as independent samples would badly overstate significance.

### 10.2 Tests

| Question | Test |
|---|---|
| Is the median TB > 0 or < 0? (H1, H3) | **Bootstrap 95% CI** of the median TB, resampling target states (10,000 resamples) |
| Is arm A better than arm B? (H2, H3 comparison) | **Wilcoxon signed-rank test** on paired per-state values |
| Several k values tested | **Holm–Bonferroni** correction across the k levels within each hypothesis |
| Does correction scale with label shift? (H4) | **Spearman ρ** between \|π_t − π_s\| and the log-loss reduction, with a bootstrap CI |

### 10.3 Always report

- Effect sizes (median differences) **with CIs**, not only p-values.
- **Sign counts**, e.g. "TB > 0 in 19 of 27 target states."
- Results **per source state**, which shows whether one source drives everything.
- The number of pairs surviving the filter (§7.5).

### 10.4 Power (be upfront)

With about 20–30 independent target states, the study can detect **moderate** effects (roughly a few thousandths of AUROC, consistently signed) but not tiny ones. A non-significant result means "no evidence of an effect at this power," **not** "no effect."

---

## 11. Sanity checks and negative controls

These must **all pass** before running the main grid on Days 5–6.

| # | Check | Expected | If it fails |
|---|---|---|---|
| S1 | AUROC before vs after P0 prior correction | **Identical** (to about 1e-12) | Bug in the correction or in AUROC computation |
| S2 | **Negative control NC:** "target" = held-out source rows | Gap ≈ 0, TB ≈ 0 for all arms | Leakage, a split bug, or an arm implementation bug |
| S3 | In-distribution AUROC of T1 and G1 on `src_val` | Plausible for ACS Income; compare with published folktables baselines as a sanity range (do not tune to match) | Encoding or label bug |
| S4 | Row-ID disjointness across all splits | `assert` passes | Fix the splitter |
| S5 | T2 at k = 32 has both classes present | Draws must be **stratified** | Re-draw with stratification |
| S6 | Re-running one cell with the same seed | Bit-identical, or within floating-point noise | Fix the seeding |

---

## 12. Implementation guide (with code sketches)

> These are **sketches** to show the structure. Check each library's current API docs, because signatures change between versions.

### 12.1 Environment

```bash
pip install folktables lightgbm scikit-learn scipy numpy pandas tabpfn
# Pin versions immediately:
pip freeze > requirements.lock
```

### 12.2 Loading data

```python
from folktables import ACSDataSource, ACSIncome

src = ACSDataSource(survey_year="2018", horizon="1-Year", survey="person")

def load_state(state):
    df = src.get_data(states=[state], download=True)
    X, y, _ = ACSIncome.df_to_numpy(df)
    return X.astype("float32"), y.astype(int)
```

### 12.3 Splits (with disjointness assertions)

```python
import numpy as np

def split_target(X, y, seed):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    pool, filt, test, orac = idx[:3000], idx[3000:4000], idx[4000:6000], idx[6000:14000]
    for a, b in [(pool, filt), (pool, test), (pool, orac), (filt, test), (filt, orac), (test, orac)]:
        assert len(np.intersect1d(a, b)) == 0
    return pool, filt, test, orac

def draw_k(pool_idx, y, k, seed):
    """Stratified k-shot draw so both classes are present."""
    rng = np.random.default_rng(seed)
    pos = pool_idx[y[pool_idx] == 1]
    neg = pool_idx[y[pool_idx] == 0]
    n_pos = max(2, round(k * len(pos) / len(pool_idx)))
    return np.concatenate([rng.choice(pos, n_pos, replace=False),
                           rng.choice(neg, k - n_pos, replace=False)])
```

### 12.4 Arms

```python
from tabpfn import TabPFNClassifier
import lightgbm as lgb

LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, verbose=-1)  # frozen after src_val

def tabpfn_predict(Xc, yc, Xtest):
    m = TabPFNClassifier()           # default settings, pinned version
    m.fit(Xc, yc)                    # "fit" = store the context
    return m.predict_proba(Xtest)[:, 1]

def add_flag(X, flag):
    return np.hstack([X, np.full((len(X), 1), flag, dtype=X.dtype)])

# T3 naive pool
def arm_T3(Xs, ys, Xk, yk, Xt):
    return tabpfn_predict(np.vstack([Xs, Xk]), np.concatenate([ys, yk]), Xt)

# T4 pool + domain indicator (test rows are target -> flag 1)
def arm_T4(Xs, ys, Xk, yk, Xt):
    Xc = np.vstack([add_flag(Xs, 0), add_flag(Xk, 1)])
    return tabpfn_predict(Xc, np.concatenate([ys, yk]), add_flag(Xt, 1))

# G3 balanced weighting
def arm_G3(Xs, ys, Xk, yk, Xt):
    w = np.concatenate([np.ones(len(ys)), np.full(len(yk), len(ys) / len(yk))])
    m = lgb.LGBMClassifier(**LGB_PARAMS).fit(np.vstack([Xs, Xk]), np.concatenate([ys, yk]), sample_weight=w)
    return m.predict_proba(Xt)[:, 1]

# G5 continued boosting from the source model
def arm_G5(g1_model, Xk, yk, Xt):
    m = lgb.LGBMClassifier(**{**LGB_PARAMS, "n_estimators": 50})
    m.fit(Xk, yk, init_model=g1_model.booster_)
    return m.predict_proba(Xt)[:, 1]
```

### 12.5 EM prior correction (Saerens et al. 2002), binary case

```python
def em_prior_correction(p_src, pi_src, max_iter=100, tol=1e-6):
    """p_src: source-model P(y=1|x) on UNLABELED target rows; pi_src: source P(y=1)."""
    pi_t = pi_src
    for _ in range(max_iter):
        num = p_src * (pi_t / pi_src)
        den = num + (1 - p_src) * ((1 - pi_t) / (1 - pi_src))
        p_t = num / den
        new_pi = p_t.mean()
        if abs(new_pi - pi_t) < tol:
            break
        pi_t = new_pi
    return p_t, pi_t
```

Check S1: `roc_auc_score(y, p_src) == roc_auc_score(y, p_t)`, which must hold because the transform is monotone.

### 12.6 Transfer benefit and statistics

```python
from scipy.stats import wilcoxon, spearmanr

def transfer_benefit(a_pool, a_src, a_tgt):
    return a_pool - max(a_src, a_tgt)

def bootstrap_median_ci(values, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(values, len(values), replace=True)) for _ in range(n)]
    return np.percentile(meds, [2.5, 97.5])

# H2: per-target-state TB for T4 and T3 (arrays aligned by state)
# stat, p = wilcoxon(tb_T4 - tb_T3)   -> then Holm-correct across k
```

### 12.7 Results storage

Write **one row per (source, target, arm, k, draw, metric)** to a single CSV or Parquet file. All figures and tests are computed from that one file, which makes the analysis reproducible and easy to audit.

---

## 13. Compute budget

| Component | Count | Estimate |
|---|---|---|
| TabPFN forward passes | ~30 pairs × 4 arms (T2–T5) × 3 k × 5 draws ≈ 1,800, plus T1 and NC | **~1–3 GPU-hours on a Colab T4** (context ≤ 8.5k rows, 2k test rows). *This is an estimate: measure it in the Day-2 timing pilot.* |
| LightGBM fits | ~30 × 4 arms × 3 k × 5 draws ≈ 1,800 | Minutes to an hour on CPU |
| Storage | Tens of thousands of CSV rows | Negligible |

**If the pilot shows TabPFN is slower than expected:** cut draws from 5 to 3, then k = 512, and keep all arms. Losing arms would hurt the hypotheses more than losing precision would.

---

## 14. What results would mean

| Pattern observed | Interpretation | Practical takeaway |
|---|---|---|
| T2 ≫ G2, but T3 TB ≤ 0; T4/T5 TB > 0; G3/G5 TB > 0 | TFMs are sample-efficient but **don't combine domains in context by themselves**; a domain flag or rebalancing fixes it | "Don't just append target rows to a TFM context: flag them or shrink the source share." |
| T3 TB > 0 even at k = 32; T4 adds little | TFMs **genuinely transfer in context** | "With a TFM, just append your few target rows." |
| All TB ≈ 0 for both families | Few target labels are best used alone *or* the source is best; no real combination benefit at these k | "Pick whichever of source-only or target-only is better; don't bother mixing." |
| G3/G5 TB > T3/T4 TB | Retraining-based adaptation combines domains better than in-context adaptation | "For adaptation, GBDT + weighting beats TFM pooling, even though TFMs win on raw small-n accuracy." |
| H4: log-loss gain grows with \|Δπ\| | Part of the natural-shift harm is label shift, fixable with **zero** labels | "Always try prior correction first; it's free." |
| H4: no relation | The ACS shift is mostly not label shift (consistent with WhyShift's Y∣X finding) | "Label-shift correction won't save you here; you need target labels." |

**Every row is publishable as an empirical finding.** That is the project's built-in safety net.

---

## 15. Risks and mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **Scooped** by a 2026 preprint | Medium | High | Re-search on Day 1 (queries in §17). If scooped, pivot to replication + extension (more states, the domain-flag probe) |
| Too few pairs survive the gap filter | Medium | Medium | Pre-registered fallback: δ = 0.005; add the ACSPublicCoverage task |
| TabPFN too slow or too memory-hungry on Colab | Low–Medium | Medium | Timing pilot on Day 2; reduce draws or N_src (keep it equal across families) |
| TabPFN license / version confusion | Low | Low | Pin the version, record the license, cite it |
| Effects tiny and non-significant | Medium | Medium | Report CIs and sign counts; a well-powered null is still a finding |
| Bug inflating results | Medium | High | Sanity checks S1–S6 before the main grid; negative control |
| Team runs out of time | Medium | High | Scope is frozen on Day 3; stretch arms only after the main grid is complete; H4 is written up on Day 7 as a guaranteed result |

---

## 16. Limitations

State these in the report, not only here:
1. **One data family** (US census) and **binary classification** only.
2. **Mainly one TFM version.** Newer TFMs with larger contexts may behave differently.
3. **Source context capped at 8k rows.** Results say nothing about TFMs with very large contexts.
4. **Ordinal encoding** of high-cardinality categoricals may disadvantage one family.
5. **State-to-state gaps are modest**, so findings may not transfer to large shifts (e.g., cross-hospital clinical data).
6. **Tuning-free strategies only.** Carefully tuned methods (e.g., TL-ANDI) may do better. We study what practitioners can do *without* validation data.

---

## 17. 14-day plan and roles

**Roles:**
- **A: Lead / analysis.** Literature, pre-registration, statistics, writing lead.
- **B: TFM engineer.** TabPFN arms, Colab runs, timing.
- **C: Data + GBDT engineer.** Data pipeline, splits, LightGBM arms, metrics.

| Day | A | B | C |
|---|---|---|---|
| **1** | **Scoop search** on arXiv/Google Scholar: "tabular foundation model few-shot domain adaptation", "TabPFN target samples distribution shift", "TabPFN domain indicator", "in-context adaptation tabular shift". Read Loza, Brima, TL-ANDI, DistPFN, WhyShift | Set up the Colab environment; pin TabPFN; run the TabPFN quick-start | Install folktables; download ACS 2018 for all states; cache to disk |
| **2** | Seeded draw of target states; implement the gap filter | **Timing pilot:** TabPFN with an 8k context + 2k test rows | Splitter with assertions (S4); stratified k-draw (S5) |
| **3** | **Pre-registration doc** (hypotheses, estimands, δ, tests, arms): **frozen** | Arms T1–T5 | Arms G1–G5; freeze LightGBM params on CA `src_val` |
| **4** | Run sanity checks S1–S6 on 3 pairs | Negative control NC | Metrics module + unit tests; P0 EM correction |
| **5** | Main grid: source **CA** | Main grid: source **TX** | Main grid: source **NY** |
| **6** | (continue grid) | (continue grid) | (continue grid) |
| **7** | **H4 analysis + draft write-up** (guaranteed result) | Re-run failed cells | Aggregation script → one results file |
| **8** | Statistics: TB CIs, Wilcoxon + Holm, per-source breakdown | Figures: AG(k) and TB(k) curves per family | Optional: full-source LightGBM row |
| **9** | Stretch (pick **one**): TabICL on T1–T4 **or** ACSPublicCoverage | Buffer | Buffer |
| **10** | Stretch (continued) / buffer | Buffer | Buffer |
| **11** | Write: methods + results | Write: intro + related work | Write: discussion + limitations |
| **12** | (continue writing) | (continue writing) | (continue writing) |
| **13** | Internal review: every claim has a figure and CI | Reproducibility: one-command rerun, README, seeds | Final figures and tables |
| **14** | Final polish + submit | | |

**Hard rules:**
- Nothing in the pre-registration changes after Day 3. Any deviation is reported as a deviation.
- No stretch arm starts before the main grid and sanity checks are complete.
- No hyperparameter ever sees `tgt_test`.

---

## 18. Deliverables

1. **Report / paper** (6–8 pages): intro, related work, method (estimands), setup, results, limitations.
2. **Key figures:**
   - Fig 1: TB(k) vs k, one line per arm, faceted by family, with CI bands.
   - Fig 2: AG(k) vs k (shows the sample-efficiency effect).
   - Fig 3: H4 scatter of \|Δπ\| vs log-loss reduction, with ρ and its CI.
   - Fig 4: Per-source breakdown (small multiples).
3. **Tables:** the main results table (median TB, CI, sign counts, Holm-adjusted p) and the pair-filter survival table.
4. **Code repo:** one-command reproduction, pinned `requirements.lock`, fixed seeds, results file.
5. **Pre-registration document** (dated, Day 3).

---

## 19. Possible extensions

After the 2 weeks, possibly for a longer project or thesis:
- **Temporal shift:** same state, 2014 → 2018. "Beyond IID" found TFMs weaker on temporal data.
- **More TFMs:** TabICL, newer TabPFN versions, TabDPT. Does real-data pretraining change transfer?
- **Clinical or cross-country data:** e.g., the DHS data used by Brima et al., which has larger shifts.
- **Smarter context selection:** retrieval (LoCalPFN) or TL-ANDI as a stronger, tuned comparison.
- **Theory:** why can a domain-indicator column help in-context learners? This connects to how attention weights context rows.
- **Fairness angle:** does few-shot adaptation change subgroup performance gaps? (Needs care with protected attributes.)

---

## 20. Glossary

| Term | Meaning |
|---|---|
| **Source / target domain** | Where training data comes from / where the model is deployed |
| **Distribution shift** | Source and target data come from different distributions |
| **Covariate / label / concept (Y∣X) shift** | P(x) changes / P(y) changes / P(y∣x) changes |
| **k-shot** | Having k labeled examples from the target domain |
| **TFM** | Tabular foundation model, pretrained so it can predict from a context of examples without training |
| **In-context learning (ICL)** | Predicting by conditioning on example rows given as input, with no weight updates |
| **Context** | The labeled rows given to a TFM at prediction time |
| **GBDT** | Gradient-boosted decision trees (e.g., LightGBM) |
| **Continued boosting** | Adding more trees to an existing GBDT using new data |
| **Domain indicator / EasyAdapt** | An extra feature marking which domain a row came from, so the model can treat domains differently |
| **Adaptation gain (AG)** | Improvement over source-only |
| **Transfer benefit (TB)** | Improvement over the better of source-only and target-only; > 0 means real transfer |
| **Negative transfer** | Combining domains makes things worse than using one alone |
| **Prior / label-shift correction** | Adjusting predicted probabilities for a changed class balance using unlabeled target data |
| **AUROC** | Probability that a random positive is scored above a random negative; ranking quality |
| **Log-loss / Brier** | Measures of probability quality; lower is better |
| **ECE** | Expected calibration error: the gap between predicted confidence and observed frequency |
| **Wilcoxon signed-rank** | Non-parametric paired test |
| **Holm–Bonferroni** | Correction for testing several hypotheses at once |
| **Bootstrap CI** | A confidence interval from resampling the data with replacement |
| **Pre-registration** | Writing hypotheses and analysis down *before* seeing results |
| **Negative control** | A condition where you know the answer should be "no effect," used to catch bugs |

---

## 21. References

**Verified during this project's literature check:**
- Hollmann et al. *Accurate predictions on small data with a tabular foundation model.* Nature, 2025. <https://www.nature.com/articles/s41586-024-08328-6>
- Gardner, Popovic & Schmidt. *Benchmarking Distribution Shift in Tabular Data with TableShift.* NeurIPS 2023 D&B. <https://arxiv.org/abs/2312.07577>
- Liu, Wang, Cui & Namkoong. *On the Need for a Language Describing Distribution Shifts: Illustrations on Tabular Datasets (WhyShift).* NeurIPS 2023 D&B. <https://proceedings.neurips.cc/paper_files/paper/2023/hash/a134eaebd55b7406ff29cd75d5f1a622-Abstract-Datasets_and_Benchmarks.html>
- Ding, Hardt, Miller & Schmidt. *Retiring Adult: New Datasets for Fair Machine Learning (folktables).* NeurIPS 2021. <https://arxiv.org/abs/2108.04884>
- Loza et al. *Empirical Evaluation of Out-Of-Distribution Performance of Tabular Foundation Models.* arXiv 2607.26000, 2026. <https://arxiv.org/abs/2607.26000>
- Purucker et al. *Beyond IID: How General Are Tabular Foundation Models, Really?* arXiv 2606.30410, 2026. <https://arxiv.org/abs/2606.30410>
- Brima et al. *Few-shot Cross-country Generalization of Tabular ML and Foundation Models for Childhood Anemia Prediction under Distribution Shift.* arXiv 2605.26589, 2026. <https://arxiv.org/abs/2605.26589>
- Cheng et al. *Realistic Evaluation of TabPFN v2 in Open Environments.* arXiv 2505.16226, 2025. <https://arxiv.org/abs/2505.16226>
- Lin & Li. *Context-Constrained Transfer Learning for Tabular Foundation Models via Data Distillation (TL-ANDI).* arXiv 2607.04809, 2026. <https://arxiv.org/abs/2607.04809>
- Lee. *Mitigating Label Shift in Tabular In-Context Learning via Test-Time Posterior Adjustment (DistPFN).* arXiv 2605.04363, 2026. <https://arxiv.org/abs/2605.04363>
- Thomas et al. *Retrieval & Fine-Tuning for In-Context Tabular Models (LoCalPFN).* NeurIPS 2024. <https://arxiv.org/abs/2406.05207>

**Foundational (from background knowledge; verify venue details before citing):**
- Saerens, Latinne & Decaestecker. *Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure.* Neural Computation, 2002.
- Lipton, Wang & Smola. *Detecting and Correcting for Label Shift with Black Box Predictors (BBSE).* ICML 2018.
- Daumé III. *Frustratingly Easy Domain Adaptation.* ACL 2007.
- Dai, Yang, Xue & Yu. *Boosting for Transfer Learning (TrAdaBoost).* ICML 2007.
- Grinsztajn, Oyallon & Varoquaux. *Why do tree-based models still outperform deep learning on typical tabular data?* NeurIPS 2022 D&B.
- Ke et al. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* NeurIPS 2017.
- Demšar. *Statistical Comparisons of Classifiers over Multiple Data Sets.* JMLR 2006.

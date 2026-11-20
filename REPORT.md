# Adaptation or Just Sample Efficiency?
### How TabPFN and LightGBM use a few target-domain labels under natural distribution shift

*Report for the N1 v2 project. Design: `N1v2_PROPOSAL.md`. Pre-registration (frozen before the
grid): `PREREG.md`. Every number below is computed from `results/results.parquet` by
`python run.py analyze`; figures are in `analysis/figs/`.*

---

## Summary

A model trained on census data from one US state usually loses accuracy in another. We gave
models k ∈ {32, 128, 512} labelled rows from the new state and measured the **transfer benefit
(TB)**: how much a source + target model beats the *better* of source-only and target-only,
within one model family. Across 14 target states (15 source→target pairs that passed a
pre-registered shift filter), four findings stand out:

1. **TabPFN combines source and target rows in context, but only slightly.** Appending k target
   rows to the source context (no flag, no tuning) beat both ingredients in 14 of 14 states at
   k = 32. The gain is tiny: median TB +0.0004 AUROC, rising to +0.0029 at k = 512. We had
   predicted no transfer (H1), so H1 is rejected in TabPFN's favour.
2. **A domain-indicator column did not reliably help TabPFN** (H2 rejected; best case +0.0017 at
   k = 512, Holm p = 0.06).
3. **Every tuning-free LightGBM strategy lost to plain source-only LightGBM at k ≤ 128.** That
   includes balanced weights, the domain feature and continued boosting: G3 TB −0.018 at k = 32
   and −0.012 at k = 128. H3 is rejected. The negative control shows that most of this harm is
   overfitting a few heavily weighted rows, not the shift itself.
4. **Zero-label prior correction usually hurt.** It lowered log-loss in only 33–40% of pairs, and
   its effect did not track the class-balance shift (H4 rejected). In 43–63% of pairs the EM
   prior estimate moved *away* from the true target prior. This is what we would expect if the
   shift is mostly a change in P(y|x), consistent with WhyShift's finding for ACS Income.

**Practical reading.** On these modest state-to-state shifts, the room for adaptation is small.
A target "oracle" with up to 4,000 target labels beats source-only by only ~0.010 AUROC. Simply
training LightGBM on *all* source rows (100k–190k) beat every k-shot strategy in nearly every
state (exploratory, §5). If you have a few target labels: with TabPFN, appending them to the
context is safe and slightly positive. With LightGBM, the tuning-free mixing rules here are
worse than ignoring the labels until k is in the hundreds.

---

## 1. Question and estimand

Is a tabular foundation model (TFM) better at *combining* source and target data, or does it only
look better because it is strong on small datasets? Accuracy alone cannot separate the two: a TFM
with an excellent target-only model will show a large gain over source-only even if it combines
nothing. TB removes that effect by comparing against each family's own better ingredient:

```
TB(k) = A_pool(k) − max(A_src, A_tgt(k))        (AUROC on 2,000 held-out target rows)
```

TB > 0 means real transfer, TB ≈ 0 means "just pick the better ingredient", and TB < 0 means
negative transfer.

## 2. Setup

**Data.** folktables ACSIncome, ACS 2018 1-Year PUMS, the 10 standard features encoded as
ordinal integer codes for both model families; label = income > $50,000. 50 states (folktables
has no DC; PR excluded).

**Pairs.** Sources CA, TX, NY. For each, 10 targets drawn at random (seeded, recorded before any
model ran) from states with ≥ 5,000 rows: 30 pairs, 27 distinct target states. A pre-registered
filter keeps pairs whose source-only AUROC drops by ≥ 0.01 from `src_val` to a separate
`tgt_filter` split (for at least one family).

**Splits.** Source: 4,000 training rows (`src_train`), 2,000 validation rows, the rest held out
as a negative-control pseudo-target. Target: 2,000 test rows (every reported number), 1,000
filter rows, a pool of up to 3,000 rows from which the k labelled rows are drawn, and an oracle set
of up to 4,000 rows. Splits are asserted disjoint. k ∈ {32, 128, 512}, 5 stratified draws each; all
arms see the same k rows for a given draw.

**Arms (all tuning-free).**

| ID | Family | Uses |
|---|---|---|
| T1 / G1 | TabPFN / LightGBM | source only |
| T2 / G2 | | k target rows only |
| T3 | TabPFN | source + k target rows in one context (naive pool) |
| T4 | TabPFN | T3 + an `is_target` column |
| T5 | TabPFN | 2,000 source rows + k target rows |
| G3 | LightGBM | source + target, each target row weighted N_src/k |
| G4 | LightGBM | G3 + `is_target` feature |
| G5 | LightGBM | G1 + 50 boosting rounds on the k target rows |
| P0 | both | EM prior correction (Saerens et al. 2002) of T1/G1 with unlabelled target features |

TabPFN: `tabpfn` 10.2.0 with the v2 classifier weights, `n_estimators=4`, KV-cache fit mode,
otherwise defaults. LightGBM: 300 trees, `num_leaves=15`, `learning_rate=0.03`, chosen once on CA
`src_val` from a 3×3 grid and frozen.

**Estimands.** Within a family, metrics are averaged over the 5 draws, then
AG(k) = A_pool − A_src and **TB(k) = A_pool − max(A_src, A_tgt(k))**. TB > 0 means mixing beat the
better of the two ingredients. The unit of analysis is the target state (a state drawn under two
sources is averaged), so pairs that share a state are not counted as independent.

**Tests.** Bootstrap 95% CI of the median (10,000 resamples of target states), Wilcoxon
signed-rank with Holm correction across k, Spearman ρ with bootstrap CI. Decision rules are in
`PREREG.md` and were fixed before the grid ran.

**Sanity gate.** Before the grid: prior correction leaves AUROC unchanged (max change 0.0);
negative control gap −0.004; in-distribution AUROC 0.870–0.899; splits disjoint; every k-draw has
both classes; a cell re-run with the same seed reproduces within 1e-6.

**Deviation from the proposal (made before freezing, reported in `PREREG.md`).** The proposal
used N_src = 8,000. On the available RTX 3050 6 GB laptop GPU, an 8.5k-row TabPFN context needs
~7.7 GiB and spills into shared memory (~100 s per pass, ~20 h grid). Following the proposal's
own fallback (§13, §15), N_src = 4,000 for **both** families, and TabPFN uses `n_estimators=4`.
Measured cost: ~10.6 s per 4.5k-row TabPFN pass; the full grid ran in ~3.5 h.

---

## 3. Results

### 3.1 Pair filter and room for improvement

15 of 30 drawn pairs passed the pre-registered filter at δ = 0.01 (no fallback needed): CA→{IA,
KS, ME, MO, MS, NY, OK, OR}, NY→{AR, FL, HI, NE, WV}, TX→{NC, OK}. That gives 14 distinct target
states. TX targets mostly had no gap: 8 of 10 TX pairs were filtered out. On kept pairs the median
source-only drop was 0.034 AUROC (max 0.067). A target oracle with up to 4,000 target labels beat
source-only by a median of only **0.010** (TabPFN 0.0095, LightGBM 0.0099). So most of the drop
reflects target states being intrinsically harder to predict, and little of it can be recovered
with target labels.

### 3.2 Main results (unit = target state, n = 14)

![Fig 1](analysis/figs/fig1_transfer_benefit.png)

| Family | Arm | k | Median TB | 95% CI | TB > 0 |
|---|---|---|---|---|---|
| TabPFN | T3 naive pool | 32 | **+0.0004** | [+0.0003, +0.0007] | 14/14 |
| | | 128 | **+0.0009** | [+0.0006, +0.0015] | 13/14 |
| | | 512 | **+0.0029** | [+0.0016, +0.0040] | 12/14 |
| | T4 + domain flag | 32 | −0.0007 | [−0.0028, +0.0012] | 6/14 |
| | | 128 | +0.0008 | [−0.0006, +0.0032] | 9/14 |
| | | 512 | +0.0048 | [+0.0020, +0.0075] | 13/14 |
| | T5 half source | 32 | −0.0027 | [−0.0041, −0.0016] | 1/14 |
| | | 128 | −0.0010 | [−0.0022, +0.0005] | 5/14 |
| | | 512 | +0.0021 | [−0.0003, +0.0039] | 9/14 |
| LightGBM | G3 balanced weights | 32 | −0.0177 | [−0.0233, −0.0109] | 0/14 |
| | | 128 | −0.0116 | [−0.0165, −0.0093] | 1/14 |
| | | 512 | −0.0017 | [−0.0052, +0.0024] | 5/14 |
| | G4 + domain feature | 32 | −0.0376 | [−0.0441, −0.0283] | 0/14 |
| | | 128 | −0.0158 | [−0.0187, −0.0142] | 0/14 |
| | | 512 | −0.0014 | [−0.0071, +0.0025] | 6/14 |
| | G5 continued boosting | 32 | −0.0430 | [−0.0455, −0.0400] | 0/14 |
| | | 128 | −0.0123 | [−0.0165, −0.0098] | 1/14 |
| | | 512 | −0.0010 | [−0.0042, +0.0021] | 6/14 |

The target-only model almost never beat source-only (at k = 512 it did so in 13% of TabPFN pairs
and never for LightGBM). TB therefore mostly equals the adaptation gain AG = A_pool − A_src
(Fig 2).

![Fig 2](analysis/figs/fig2_adaptation_gain.png)

### 3.3 Pre-registered hypotheses

| | Prediction | Verdict | Evidence |
|---|---|---|---|
| **H1** | Naive TabPFN pooling (T3) has median TB ≤ 0 at k ≤ 128 | **Rejected** | CI entirely above 0 at k = 32 and 128 |
| **H2** | Domain flag (T4) raises TB over T3 | **Rejected** | Median T4−T3: −0.0013 (k=32, Holm p=0.18), +0.0004 (128, p=0.90), +0.0017 (512, p=0.06) |
| **H3** | LightGBM balanced weights (G3) has TB > 0 at k ≥ 128 and beats T3 | **Rejected** | G3 TB CI below 0 at k=128 and spans 0 at 512; G3 < T3 (Holm p = 0.0002 and 0.013) |
| **H4** | Log-loss reduction from prior correction grows with \|Δπ\| | **Rejected** | ρ = +0.19 [−0.24, +0.56] (TabPFN), +0.09 [−0.35, +0.50] (LightGBM); AUROC change exactly 0 |
| D1 | (descriptive) TabPFN target-only beats LightGBM target-only | Holds | +0.040 AUROC at k=32 (13/14), +0.029 at 128, +0.017 at 512 (14/14) |

### 3.4 Negative control

Negative control: the "target" is held-out rows from the source state itself, so there is no
shift. The largest positive TB anywhere was **+0.0009**, so there is no sign of leakage. T3's
negative-control TB (−0.0001, +0.0003, +0.0008 at k = 32, 128, 512) is only modestly below its
TB on real shifts (+0.0004, +0.0009, +0.0029). Part of TabPFN's positive TB is therefore just
"more rows in context" rather than target-specific information. The real-shift excess grows with
k (about +0.0005 at k=32, +0.002 at k=512). LightGBM's G4/G5 negative-control TB at k = 32 is
−0.034 and −0.049, about as negative as on real shifts. Their harm comes from up-weighting or
over-fitting a handful of rows, not from the distribution shift.

### 3.5 Per source

![Fig 4](analysis/figs/fig4_per_source.png)

The pattern holds for every source state (`results/tables/per_source.csv`). TX contributes only
two target states, so its panel is noisy.

### 3.6 Label shift (H4)

![Fig 3](analysis/figs/fig3_label_shift.png)

The median class-balance shift was |Δπ| = 0.079. EM prior correction never changed AUROC (sanity
check S1, max change 0.0). However, it raised log-loss in most pairs (median change −0.0014
TabPFN, −0.0061 LightGBM, where negative means worse). Its estimated target prior moved *away*
from the truth in 43% (TabPFN) and 63% (LightGBM) of pairs. EM assumes P(x|y) is fixed; when the
income–feature relationship itself shifts, that assumption fails. This is consistent with
WhyShift's finding that Y|X shift dominates ACS Income.

---

## 4. What the results mean

Mapped onto the proposal's §14 outcome table, the observed pattern matches the row **"T3 TB > 0
even at k = 32; T4 adds little"** ("with a TFM, just append your few target rows"). It is the
reverse of the row "G3/G5 TB > T3/T4 TB". In-context adaptation beats retraining-based
adaptation here because TabPFN's combination is *safe*, not because it is large. TabPFN's
attention seems to treat a few extra rows as a mild nudge, while LightGBM's fixed weighting and
boosting rules over-commit to them. Two caveats matter:

- **Effect sizes are small.** TabPFN's positive TB is 0.0004–0.003 AUROC, of the same order as
  the negative-control drift. It is consistently signed and statistically clear, but practically
  minor.
- **The room for gains is small on these shifts** (oracle gap ~0.01). Stronger shifts, such as
  cross-hospital or cross-country data, could change the ranking.

## 5. Exploratory analyses (not pre-registered)

| Analysis | Result (14 states) |
|---|---|
| LightGBM on **all** source rows vs 4k | +0.0154 AUROC [+0.0129, +0.0170], better in 14/14 |
| Best TabPFN k-shot arm − full-source LightGBM | −0.0079 (k=32, 0/14), −0.0071 (128, 1/14), −0.0052 (512, 5/14) |
| Best LightGBM k-shot arm − full-source LightGBM | −0.029, −0.025, −0.013 (0/14 at every k) |
| Native categorical vs ordinal LightGBM | −0.0030 [−0.0124, −0.0007] |
| H4 on kept pairs only / per pair | ρ between +0.10 and +0.26; every CI spans 0 |

More source data beats few-shot target data by a wide margin here. The N_src = 4,000 cap lowers
absolute AUROC, but every TB compares arms within a family at the same N_src, so the cap does
not bias TB toward either family.

## 6. Limitations

1. One data family (US census, 2018) and binary classification only.
2. One TFM (TabPFN v2 weights, `n_estimators=4`); newer TFMs with larger contexts may differ.
3. Source context capped at 4,000 rows (GPU memory); the proposal planned 8,000.
4. 14 target states give power for consistent effects of a few thousandths of AUROC, not
   smaller ones. Non-significant results mean "no evidence", not "no effect".
5. Ordinal encoding for both families (native categoricals did not help LightGBM, §5).
6. Tuning-free strategies only; a tuned weight or TL-ANDI-style selection might do better.
7. SEX and RAC1P are used as features for comparability; no fairness claims are made.

## 7. Reproducibility and process notes

- `python run.py all` rebuilds data → sanity → grid → analysis. Every result row carries the
  config hash `10c91be58dd2`; the grid refused to start without a sanity stamp for that hash.
- Sanity gate S1–S6 + unit tests: 34 passed before the grid; app tests: 7 passed.
- **Bug found and fixed during the grid:** the negative-control label `NC` collided with North
  Carolina's state code. The grid was stopped, the label renamed to `NEGCTRL`, a guard and a
  regression test added, and the three affected stage-A cells re-run before any stage-B cell
  existed. No reported number is affected.
- No fresh literature search was run during implementation; re-run the proposal §17 scoop check
  before any external submission.

## References

See `N1v2_PROPOSAL.md` §21. Key: Hollmann et al. 2025 (TabPFN, *Nature*); Ding et al. 2021
(folktables); Liu et al. 2023 (WhyShift); Gardner et al. 2023 (TableShift); Saerens et al. 2002
(EM prior correction); Daumé 2007 (EasyAdapt); Ke et al. 2017 (LightGBM).

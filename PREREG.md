# Pre-registration: Adaptation or Just Sample Efficiency?

**Frozen: 2026-11-20, before the main grid was run.** Committed in the Phase 2 branch; the grid
(Phase 3) refuses to start unless the sanity gate passed for the exact `config.yaml` hash that
was frozen here. Any change after this point is listed under *Deviations* at the bottom.

Scientific design: `N1v2_PROPOSAL.md`. Engineering: `PRD.md`. Settings: `config.yaml`.

## 1. Data and pairs
- folktables ACSIncome, ACS 2018 1-Year, 10 standard features, **ordinal integer codes** for both
  families. Label: income > $50,000.
- State pool: the 50 states (PR excluded; folktables has no DC). Eligible targets: ≥ 5,000 ACSIncome rows.
- Sources CA, TX, NY. Per source, 10 targets drawn with `numpy.default_rng(crc32(seed|targets|SRC))`
  from the sorted eligible list excluding the source. Seed `20260927`. Written to
  `results/pairs_drawn.csv` before any model ran.

## 2. Splits (per pair)
- Source: `src_train` **4,000**, `src_val` 2,000, remainder = held-out (negative-control
  pseudo-target).
- Target: `tgt_test` 2,000; `tgt_filter` 1,000; `tgt_pool` = min(3,000, max(1,000, rest/2));
  `tgt_oracle` = remainder up to **4,000**. Disjointness asserted by index (S4).
- **Design change from the proposal, made before freezing (from the Day-2 timing pilot,
  `results/pilot_timing.json`):** the proposal's N_src = 8,000 needs ~7.7 GiB for an 8.5k-row
  TabPFN context, more than the 6 GB GPU available, and spills to shared memory (~100 s per pass,
  ~20 h grid). Following the proposal's own fallback (§13, §15: "reduce N_src, keep it equal
  across families"), N_src = 4,000 for both TabPFN and LightGBM, T5 uses 2,000 source rows, and
  the oracle is capped at 4,000 rows.
- k ∈ {32, 128, 512}; 5 stratified draws per k (class ratio of the pool, ≥ 2 per class). The same
  k-rows are used by every arm for a given (pair, k, draw).

## 3. Pair filter
gap = AUROC(source model on `src_val`) − AUROC(source model on `tgt_filter`), using T1 and G1.
Keep the pair if gap ≥ δ = 0.01 for at least one family. If fewer than 12 pairs survive, δ = 0.005
(reported). The filter uses `tgt_filter` only, never `tgt_test`.

## 4. Arms (all tuning-free)
T1–T5 and G1–G5 exactly as in proposal §8.2; P0 = EM prior correction (Saerens 2002) of T1/G1
using unlabelled `tgt_test` features; NC = all arms with the held-out source as pseudo-target.
- TabPFN: package `tabpfn==10.2.0` with the **TabPFN v2 classifier weights** (ungated; v2.5+ need
  a separate license acceptance), `random_state=0`, `n_estimators=4` (the v2 release default; the
  10.x package default of 8 doubles compute for this study), `fit_mode="fit_with_cache"` (same
  model, the context is encoded once). Otherwise default settings, never tuned.
- LightGBM: `n_estimators=300`, `min_child_samples=20`; `num_leaves` × `learning_rate` chosen once
  from {15,31,63} × {0.03,0.05,0.1} on CA `src_val` (`results/lgb_tuning.csv`), then frozen.
  **Frozen: `num_leaves=15`, `learning_rate=0.03`** (CA src_val AUROC 0.894).
  For target-only training (G2, G5) `min_child_samples = min(20, max(1, k // 10))` so trees can
  split at k = 32 (a fixed rule, not tuned).
- G3/G4 target weight = N_src / k. G5 = 50 extra boosting rounds from G1. T5 = first 2,000 rows
  of `src_train` + k.
- Oracle (context only): T/G trained on `tgt_oracle` (skipped if < 500 rows).

## 5. Estimands
On `tgt_test`, within one family, metric averaged over the 5 draws first:
- AG(k) = A_pool(k) − A_src; TB(k) = A_pool(k) − max(A_src, A_tgt(k)).
- Primary metric AUROC (H1–H3); log-loss and Brier for H4.

## 6. Unit of analysis
**Target state.** A target drawn under more than one source is averaged across sources (primary);
per-source results are also reported. Pairs are not treated as independent.

## 7. Hypotheses and decision rules
| ID | Hypothesis | Decision rule |
|---|---|---|
| H1 | T3 median TB ≤ 0 at k ∈ {32, 128} | Rejected at a k if the 95% bootstrap CI (10,000 resamples of target states) of the median TB lies entirely above 0. Overall: rejected if rejected at any k ≤ 128. |
| H2 | T4 increases TB vs T3 | Two-sided Wilcoxon signed-rank on per-state TB(T4) − TB(T3), Holm across the 3 k. Supported at k if Holm p < 0.05 **and** median difference > 0. Overall: supported if supported at ≥ 1 k. |
| H3 | G3 TB > 0 at k ≥ 128 and G3 TB > T3 TB | At each k ∈ {128, 512}: CI of median TB(G3) entirely above 0, median TB(G3) − TB(T3) > 0, and Wilcoxon (Holm across the 2 k) p < 0.05. Overall: supported only if all three hold at both k. |
| H4 | At k = 0, log-loss reduction from P0 correlates positively with \|π_t − π_s\| | Per family, Spearman ρ across target states (x and y averaged across sources), 95% bootstrap CI. Supported if CI lower bound > 0 (both families for an overall "supported"). Uses **all drawn pairs** (not only filter survivors), because the filter concerns room for labelled adaptation. Brier ρ reported alongside. π_t is the test-set positive rate, used only for this analysis, never by a model. |
| D1 | TabPFN target-only beats LightGBM target-only at small k | Descriptive only (median difference, sign count). |

## 8. Sanity gate (S1–S6)
Must pass before the grid: S1 AUROC unchanged by P0 (< 1e-12); S2 negative control gap |·| < 0.02
and TB ∈ (−0.03, 0.01) for every pooled arm (positive TB on same-distribution data would indicate
leakage; a small negative TB from up-weighting k noisy rows is allowed); S3 in-distribution
AUROC ∈ (0.80, 0.93); S4 disjoint splits; S5 both classes in every k-draw; S6 bit-reproducible cell.

## 9. Reporting commitments
Effect sizes with CIs, sign counts, per-source breakdown, number of pairs surviving the filter,
negative-control table. Every hypothesis is reported whatever its outcome. An "oracle-tuned"
weight is not run.

## 10. Day-1 scoop check
No fresh literature search was run during implementation. The novelty claim rests on the
proposal's related-work table (as of 2026-09-27: Loza 2607.26000, Brima 2605.26589, TL-ANDI
2607.04809, DistPFN 2605.04363, Purucker 2606.30410). **Re-run the proposal §17 queries before any
external submission.**

## Deviations and post-freeze notes
- **No change to hypotheses, estimands, filter, arms, sizes or tests after freezing.**
- *Bug fix (not a design change):* the negative-control pseudo-target was labelled `NC`, which is
  also North Carolina's state code; TX→North Carolina had silently run the control. The label was
  renamed to `NEGCTRL` (split seeds unchanged), a guard and regression test were added, the sanity
  gate re-passed and the three affected stage-A cells were re-run before any stage-B cell existed.
- *Exploratory, added after the grid (Phase 6, clearly labelled, not used for any verdict):*
  full-source LightGBM, native-categorical LightGBM, and H4 sensitivity (kept pairs; per pair).

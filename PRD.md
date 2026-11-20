# PRD: Few-Shot Adaptation Lab
### Implementation plan and demo app for "Adaptation or Just Sample Efficiency?" (N1 v2)

*Source of truth for the science: `N1v2_PROPOSAL.md`. This PRD turns it into a buildable project with a demo-first design. Where the two disagree, the proposal wins on science and this PRD wins on engineering.*

---

## 1. Product overview

**What we are building.** Two things from one codebase:

1. **The experiment pipeline**: a reproducible grid that measures *transfer benefit* (TB) of TabPFN vs LightGBM when k target-state labels are added to source-state census data (ACS Income, about 30 source→target pairs, k ∈ {32, 128, 512}, arms T1–T5, G1–G5, P0, NC).
2. **The demo app ("Adaptation Lab")**: an interactive Streamlit app that lets an audience pick a source and target state, drag a "number of target labels" slider, and watch the arms compete live, backed by a precomputed results cache so nothing ever stalls on stage.

**One-line pitch for the demo.** *"A model trained in California meets Ohio. You can label 32 Ohio people. What do you do with them? We tested every cheap option so you don't have to."*

**Primary users.**

| User | Needs |
|---|---|
| Evaluator / audience (demo) | Understand the question and the answer in under 5 minutes, with no ML background required |
| The team (research) | A correct, reproducible, pre-registered pipeline that finishes in the time budget |
| Future reader of the repo | One command to reproduce every figure |

**Non-goals.** Proposing a new adaptation method, fairness claims, tuning any hyperparameter on target data, serving the app publicly at scale.

---

## 2. Goals, success metrics, demo principles

### 2.1 Goals

| ID | Goal | Measure of done |
|---|---|---|
| G-1 | Run the full pre-registered grid | `results.parquet` has every (source, target, arm, k, draw, metric) row, with S1–S6 passing |
| G-2 | Answer H1–H4 with CIs and sign counts | `analysis/` emits the main table and Fig 1–4 from the one results file |
| G-3 | Ship a demo that cannot fail live | App runs fully offline from cache in under 3 s per interaction |
| G-4 | One-command reproduction | `make all` (or `python run.py all`) rebuilds data → grid → stats → figures → app cache |

### 2.2 Demo-friendliness principles (these drive design decisions below)

1. **Cache first, compute second.** Every number the demo shows comes from the precomputed file by default. Live computation is an opt-in "Run it live" button, shown only for a small pair.
2. **Never block on the network or GPU.** Census data and results are bundled/cached. TabPFN live runs are limited to one pair, one k, and have a precomputed fallback if they exceed 20 s.
3. **One story, three beats.** (a) Shift hurts, (b) few labels help, (c) *how you use them* matters. The app opens on this narrative, not on a settings panel.
4. **Plain language first, jargon on hover.** "Transfer benefit" is always accompanied by the sentence "did mixing beat the better of the two ingredients?"
5. **Always a safe default.** The app opens on a pre-selected "wow" pair (chosen *by the pre-registered seeded draw*, not by cherry-picking; see §9.3) and never shows an empty or error state.
6. **Results are honest in the demo too.** Negative and null results are shown with the same prominence; the app displays CIs and sign counts, not just means.

---

## 3. Scope

### 3.1 In scope (MVP)
- Data pipeline for ACS Income 2018 (folktables), splits, pair filter.
- Arms T1–T5, G1–G5, P0 (EM prior correction), NC (negative control).
- Metrics: AUROC, log-loss, Brier, ECE, accuracy.
- Stats: bootstrap median CI, Wilcoxon + Holm, Spearman + bootstrap CI.
- Figures 1–4, main table, pair-filter table.
- Streamlit demo app (4 pages, §9).
- Pre-registration doc, README, pinned requirements.

### 3.2 Stretch (only after the main grid and S1–S6 are done; pick one)
- TabICL on T1–T4, **or** ACSPublicCoverage task. Full-source LightGBM row if cheap.

### 3.3 Out of scope
Multi-task benchmarks, new methods, hyperparameter tuning on target, deployment.

---

## 4. Architecture and repo layout

```
adaptation-lab/
├── README.md                  # 1-page quickstart + demo script link
├── PRD.md  N1v2_PROPOSAL.md  PREREG.md
├── requirements.lock          # pinned (pip freeze)
├── Makefile                   # make data | pilot | sanity | grid | analyze | app | all | demo-cache
├── config.yaml                # seeds, k values, N_src, delta, LGB params, target draw seed
├── src/
│   ├── data.py                # load_state(), cache to parquet, encoding
│   ├── splits.py              # split_source(), split_target(), draw_k(), disjointness asserts
│   ├── pairs.py               # seeded target-state draw, gap filter
│   ├── arms_tabpfn.py         # T1–T5
│   ├── arms_lgb.py            # G1–G5
│   ├── prior.py               # EM prior correction (P0)
│   ├── metrics.py             # auroc, logloss, brier, ece, acc
│   ├── grid.py                # resumable grid runner → results rows
│   ├── stats.py               # TB, AG, bootstrap, Wilcoxon, Holm, Spearman
│   └── sanity.py              # S1–S6 as pytest tests
├── tests/                     # pytest: metrics, splits, EM, stats
├── data/                      # cache/ (parquet per state)  -- gitignored except demo bundle
├── results/
│   ├── results.parquet        # the single source of truth (long format)
│   ├── grid_state.json        # completed-cell ledger for resume
│   └── demo_cache/            # small, git-tracked: per-pair summaries + sample predictions
├── analysis/
│   ├── make_tables.py  make_figs.py
│   └── figs/                  # fig1..fig4 .png/.svg
├── app/
│   ├── app.py                 # Streamlit entry
│   ├── pages/ 1_Story.py 2_Playground.py 3_Scoreboard.py 4_Label_Shift.py
│   └── components.py          # charts, glossary tooltips, state map
└── notebooks/
    └── 00_walkthrough.ipynb   # colab-ready fallback demo (same cache)
```

**Key design decisions**

| Decision | Choice | Why |
|---|---|---|
| Results store | One long-format parquet, one row per (source, target, arm, k, draw, metric) | Everything (stats, figs, app) derives from it; auditable |
| Grid execution | Resumable: ledger of finished cells, write shards every N cells | Colab disconnects must not lose work |
| Config | Single `config.yaml`, hashed into every results row | Prevents mixing runs with different settings |
| Demo UI | Streamlit + Plotly | Fastest path to interactive, demo-friendly, runs locally |
| TabPFN location | GPU only in Colab for the grid; app uses cache by default | Laptop demo without GPU still works |
| Backup demo | Colab/Jupyter notebook reading the same cache | Second path if the laptop fails |

---

## 5. Functional requirements (pipeline)

Each requirement has an ID, acceptance criteria (AC), and the proposal section it implements.

### FR-1 Data pipeline (§7.1–7.2)
- Download ACS 2018 1-Year person data for all 50 states + PR (folktables), cache each state as parquet.
- Feature set = ACSIncome 10 features, **ordinal integer encoding** (same for both families).
- AC: `load_state("CA")` returns `(X float32 [n,10], y int)` in < 2 s from cache; row IDs retained for disjointness asserts; state sizes table saved to `results/state_sizes.csv`.

### FR-2 Pair construction (§7.3, §7.5)
- Sources: CA, TX, NY. Targets: per source, seeded random draw of 10 states with ≥ 5,000 rows, excluding the source. Seed lives in `config.yaml`.
- Pair filter: keep if source-only gap on `tgt_filter` ≥ δ = 0.01 AUROC for at least one family; fallback δ = 0.005 if < 12 pairs survive (logged as a deviation).
- AC: `pairs.csv` lists all ~30 pairs with gap values and `kept` flag; count printed.

### FR-3 Splits (§7.4)
- Source: `src_train` 8,000, `src_val` 2,000. Target: `tgt_pool` (3,000 in the sketch; ≥ 1,000 required), `tgt_filter` 1,000, `tgt_test` ≥ 2,000, `tgt_oracle` ≤ 8,000.
- Stratified k-draws (both classes always present, min 2 positives), 5 seeds each.
- AC: S4 (row-ID disjointness) and S5 (both classes at k = 32) pass as tests.

### FR-4 Arms (§8.2)
Implement exactly as specified; every arm is tuning-free.

| ID | Implementation note |
|---|---|
| T1 | TabPFN context = `src_train` |
| T2 | context = k target rows |
| T3 | context = src_train + k target |
| T4 | T3 + `is_target` column (test rows = 1) |
| T5 | context = 4k source + k target (fixed ratio) |
| G1–G5 | LightGBM: source-only, target-only, balanced weights (w = N_src/k), + `is_target`, continued boosting (50 rounds from G1) |
| P0 | EM prior correction on T1/G1 using unlabeled `tgt_test` features |
| NC | Pseudo-target = held-out *source* rows, run through every arm |

- AC: each arm is a pure function `(source data, k-rows, test X) → probabilities`; unit-tested on a tiny synthetic dataset; TabPFN version pinned and recorded with the license note.

### FR-5 Metrics (§9)
- AUROC, log-loss, Brier, ECE (15 bins), accuracy@0.5, computed on `tgt_test` only.
- AC: unit tests against sklearn reference values; clip probabilities to [1e-7, 1−1e-7] before log-loss.

### FR-6 Grid runner
- Iterates pair × arm × k × draw; skips completed cells; writes shards; logs wall time per cell (feeds the compute estimate).
- AC: kill and restart mid-run resumes without duplicates; identical seed reproduces within floating-point noise (S6).

### FR-7 Statistics (§10)
- Per (pair, arm, k): average over 5 draws. Unit of analysis = target state.
- TB(k) = A_pool − max(A_src, A_tgt(k)) **within one family**; AG(k) = A_pool − A_src.
- Bootstrap 95% CI of median TB (10,000 resamples over target states); Wilcoxon signed-rank for H2/H3 comparisons with Holm across k; Spearman ρ with bootstrap CI for H4.
- Always emit sign counts ("TB > 0 in x of n states") and per-source breakdown.
- AC: `analysis/make_tables.py` outputs the H1–H4 verdict table with accept/reject per the proposal's rejection rules.

### FR-8 Sanity checks (§11), gate before the main grid
S1 AUROC invariant under EM correction; S2 negative control gap ≈ 0; S3 in-distribution AUROC plausible; S4 disjoint splits; S5 stratified draws; S6 seed reproducibility.
- AC: `make sanity` exits non-zero if any fails; the grid refuses to start unless a `sanity_passed` stamp exists for the current config hash.

### FR-9 Figures and tables (§18)
Fig 1 TB(k) per arm faceted by family with CI bands; Fig 2 AG(k); Fig 3 H4 scatter with ρ; Fig 4 per-source small multiples; main results table; pair-filter survival table.
- AC: all generated by one command from `results.parquet`; also exported to `results/demo_cache/` as the app's inputs.

---

## 6. Demo requirements (app)

### 6.1 Pages

| Page | Purpose | Contents |
|---|---|---|
| **1. The Story** (landing) | 90-second narrative | Three animated beats: (1) US map, source state highlighted, accuracy drops in a target state; (2) "you can label k people" slider, curves rise; (3) punchline card: *how you combine matters*. One "Start playground" button. |
| **2. Playground** | Interactive core | Source dropdown (CA/TX/NY), target dropdown (kept pairs only), k slider (32/128/512), arm checkboxes. Shows bar chart of AUROC per arm with source-only and target-only reference lines, and a big **TB badge** per family (green positive transfer / grey none / red negative). Hover shows the plain-language explanation. Toggle "show confidence (5 draws)". |
| **3. Scoreboard** | The research answer | Table of H1–H4: hypothesis in plain words, verdict (supported / rejected / inconclusive), effect size + CI, sign counts. Fig 1 and Fig 2 interactive. Per-source tabs. |
| **4. Label-Shift Lab** | The "free fix" beat | Scatter of |Δπ| vs log-loss reduction (Fig 3). Pick a target state, see its predicted-probability histogram before/after prior correction, and a live "AUROC unchanged ✔" check (S1 shown as a feature). |

### 6.2 Demo functional requirements

| ID | Requirement | AC |
|---|---|---|
| D-1 | **Cache-backed mode (default).** All pages render from `results/demo_cache/` | Works with network off and no GPU; each interaction < 1 s |
| D-2 | **Live mode (opt-in).** "Run it live" button re-runs one pair at one k with a single draw. LightGBM arms always live (seconds). TabPFN arms live only if a GPU is detected; otherwise labelled "cached" | Live run completes ≤ 20 s or auto-falls back to cache with a visible "using cached result" note |
| D-3 | **Pre-warmed.** App start loads cache and (if GPU) warms the TabPFN model once | First interaction not slower than later ones |
| D-4 | **Jargon-free labels with tooltips** driven by a glossary dict (from proposal §20) | Every metric/arm name has a ≤ 15-word tooltip |
| D-5 | **Demo script mode.** Sidebar toggle "Guided tour" steps through the 5-minute script (§10) with next/back buttons that set the right pair/k automatically | Tour reaches the end without manual input |
| D-6 | **Honest-results banner.** Static note: "Hypotheses were pre-registered; null and negative results are shown." Plus the limitation list on a collapsible panel | Visible on Scoreboard |
| D-7 | **Export.** Download buttons for the current chart (PNG) and the results CSV | Works offline |
| D-8 | **Fail-safe.** Any exception renders a friendly card and a "use cached result" action; never a stack trace | Tested by forcing a missing-file error |
| D-9 | **Backup path.** `notebooks/00_walkthrough.ipynb` reproduces Playground and Fig 1–3 from the same cache; runs on Colab free tier | Executes top to bottom in < 3 min |
| D-10 | **Presentation CSS.** Large fonts (≥ 18 px body), high-contrast colours that survive a projector, colour-blind-safe palette, no scrolling on the Playground at 1080p | Visual check at 1920×1080 and 1280×720 |

### 6.3 Demo cache contract

`results/demo_cache/` (target < 25 MB, git-tracked):
- `summary.parquet`: (source, target, arm, k, metric) → mean, std, n_draws (small).
- `pairs.csv`, `state_sizes.csv`, `hypothesis_verdicts.json`.
- `predictions_sample/{src}_{tgt}_k{k}.npz`: 300 test rows of y, probabilities for each arm (powers histograms in the Label-Shift Lab).
- `figs/`: static fallback PNGs.
- Version stamp = config hash; the app warns if it mismatches the code.

### 6.4 Choosing the featured pair honestly
The default pair is the first **kept** pair from the seeded target draw for CA, not the pair with the most dramatic result. The Playground includes a "Surprise me" button that picks a random kept pair using the same seed discipline. This keeps the demo consistent with the "no circular selection" rule in proposal §7.3.

---

## 7. Non-functional requirements

| Area | Requirement |
|---|---|
| Reproducibility | Fixed seeds, pinned `requirements.lock`, config hash in every row, one-command rebuild |
| Performance | Full grid ≤ ~3 GPU-hours (T4) + ≤ 1 CPU-hour; app interactions < 1 s cached |
| Robustness | Resumable grid; app works offline; graceful fallbacks (D-2, D-8) |
| Portability | Windows 11 laptop for the app; Colab T4 for the grid; Python 3.10–3.11 pinned |
| Correctness | Pytest suite for metrics, splits, EM, TB math; sanity gate before the grid |
| Ethics / licensing | SEX and RAC1P noted as protected attributes, no fairness claims; TabPFN license text recorded in README |
| Accessibility | Colour-blind-safe palette, text alternatives for charts |

---

## 8. Step-by-step implementation plan

Aligned to the proposal's 14 days. Roles: **A** lead/analysis, **B** TFM engineer, **C** data + GBDT + app engineer. Each phase has an exit gate; do not move on until it passes.

### Phase 0: Setup and scoop check (Day 1)
1. Create repo skeleton (§4), `config.yaml`, `Makefile`, virtualenv; **A** runs the scoop search (queries in proposal §17) and logs findings in `PREREG.md` appendix.
2. **B** sets up Colab, installs pinned `tabpfn`, runs the quick-start, records version and license.
3. **C** installs folktables, downloads ACS 2018 for all states, caches to parquet, writes `state_sizes.csv`.
- *Gate:* `load_state("CA")` works from cache; TabPFN predicts on a toy set; scoop result documented.

### Phase 1: Foundations (Day 2)
4. **A** seeded target-state draw → `pairs.csv` (before any test results are seen).
5. **B** timing pilot: TabPFN with 8k context + 2k test; extrapolate grid hours; decide whether to cut draws (5→3) or k = 512.
6. **C** `splits.py` with assertions; stratified `draw_k`. Write tests S4, S5.
- *Gate:* splits tests green; pilot time estimate recorded.

### Phase 2: Arms and metrics (Days 3–4)
7. **C** `metrics.py` + unit tests; `arms_lgb.py` (G1–G5); freeze LightGBM params by a small grid on CA `src_val` only, then write them to `config.yaml`.
8. **B** `arms_tabpfn.py` (T1–T5); `prior.py` (EM) with **C**.
9. **A** writes and freezes `PREREG.md` (hypotheses, estimands, δ, tests, arms). **Frozen on Day 3.**
10. Run S1–S6 on 3 pairs, including the negative control (NC).
- *Gate:* `make sanity` green; `sanity_passed` stamp written. No grid run before this.

### Phase 3: Main grid (Days 5–6)
11. Apply the pair filter; log survivors (fallback δ = 0.005 if < 12, report as deviation).
12. Run the grid by source: **C** → NY (CPU-heavy G arms), **B** → TX, **A** or **B** → CA. Resumable shards merged into `results.parquet`.
13. Monitor with a progress line per shard; re-run failed cells.
- *Gate:* ledger shows all cells complete; row counts match expected product; no NaN metrics.

### Phase 4: Analysis (Days 7–8)
14. **A** H4 analysis first (guaranteed result); then TB CIs, Wilcoxon + Holm, sign counts, per-source breakdown.
15. **B** Fig 1–4. **C** aggregation script → `summary.parquet` + `hypothesis_verdicts.json` into `demo_cache/`.
- *Gate:* every hypothesis has a verdict (supported / rejected / inconclusive) with a CI.

### Phase 5: Demo build (Days 8–11, in parallel with stretch/buffer)
16. **C** scaffold Streamlit app, load cache, build Playground (D-1) first, since it is the demo core.
17. Add Scoreboard (verdicts + Fig 1/2), then Label-Shift Lab (Fig 3, S1 check), then Story page.
18. Glossary tooltips (D-4), guided tour (D-5), fail-safes (D-8), presentation CSS (D-10).
19. Optional live mode (D-2) for one pair; time it, enforce the 20 s fallback.
20. **B** builds the Colab backup notebook (D-9).
- *Gate:* full dry run of the 5-minute script (§10) on the presentation laptop, offline.

### Phase 6: Stretch / buffer (Days 9–10)
21. Only if gates above are green: TabICL on T1–T4 *or* ACSPublicCoverage. Otherwise spend the time hardening the demo.

### Phase 7: Write-up and release (Days 11–14)
22. Report (6–8 pages), README with one-command reproduction, final figures.
23. **A** internal review: every claim has a figure and CI; deviations from prereg listed.
24. Final demo rehearsal ×2 (one with a teammate playing the sceptical evaluator); freeze the repo; tag release.

---

## 9. Demo UX details

### 9.1 Playground wireframe

```
┌───────────────────────────────────────────────────────────────┐
│  Source [California ▼]   Target [Ohio ▼]   Labels k  ●──○──○  │
├───────────────────────────────┬───────────────────────────────┤
│  AUROC by strategy            │   Did mixing help?            │
│  ▇ Source only  ····· line    │   TabPFN   ● naive  –0.004 🔴 │
│  ▇ Target only  ····· line    │            ● +flag  +0.006 🟢 │
│  ▇ Naive pool (T3)            │   LightGBM ● weights +0.003 🟢│
│  ▇ + domain flag (T4)         │                               │
│  ▇ Rebalanced (T5)            │   "Transfer benefit = pooled  │
│  [GBDT arms in 2nd colour]    │    score − better ingredient" │
├───────────────────────────────┴───────────────────────────────┤
│  [Run it live ▶]  [Surprise me 🎲]  [Show 5-draw spread ☐]    │
└───────────────────────────────────────────────────────────────┘
```
(Numbers above are placeholders, not results.)

### 9.2 Visual language
- Two families = two hues (TabPFN, LightGBM); arms within a family = shades. TB badge: green / grey / red, always with a text label and sign for colour-blind users.
- Every chart has a one-sentence takeaway title generated from the data ("At k = 32 flagging target rows beat naive pooling in 6 of 8 states").

### 9.3 Honesty guards
- Takeaway titles are generated from verdict logic, so a null result produces a null title, never a spun one.
- The "Surprise me" and default pair use the pre-registered draw only.

---

## 10. Five-minute demo script

| Min | Page | Say | Do |
|---|---|---|---|
| 0:00 | Story | "A model trained in California is deployed in Ohio. It gets worse." | Show map + gap |
| 0:45 | Story | "You can afford 32 Ohio labels. Which strategy?" | Slider to 32 |
| 1:15 | Playground | "Foundation model vs boosted trees, same data, every cheap strategy." | Show bars; point to source-only and target-only lines |
| 2:15 | Playground | "Transfer benefit asks whether mixing beats the better ingredient." | Read the TB badges; toggle k to 128 |
| 3:00 | Playground | "Live:" | Click **Run it live** (cached fallback ready) |
| 3:30 | Label-Shift Lab | "Zero labels: prior correction fixes probabilities, never the ranking." | Show AUROC-unchanged check |
| 4:15 | Scoreboard | "We pre-registered four hypotheses; here's what held." | Show verdict table, incl. any rejected |
| 4:45 | Scoreboard | Limitations and next steps | Close |

**Rehearsal checklist**: offline run; backup notebook open in a tab; backup screenshots in slides; presentation laptop battery and display scaling checked; cache version stamp matches.

---

## 11. Risks and mitigations (PRD level; see proposal §15 for research risks)

| Risk | Impact | Mitigation |
|---|---|---|
| TabPFN live run slow or GPU missing during demo | Demo stalls | Cache-by-default; 20 s timeout fallback; label clearly "cached" |
| Colab disconnect mid-grid | Lost hours | Resumable ledger + shards; save to Drive every shard |
| Results are mostly null | Demo feels flat | The Story and Scoreboard are written to present null/negative as findings (proposal §14); Label-Shift Lab is a guaranteed positive "feature check" |
| App built too late | No demo | Playground built first and against a **mock cache** from Day 4 sanity runs, so UI work never waits for the grid |
| Cache and code drift | Wrong numbers shown | Config-hash stamp check in app |
| Data download fails on demo day | Crash | Demo never downloads; bundled cache only |
| Scope creep to stretch work | Missed gates | Stretch locked until Phase 3 and 4 gates pass |

---

## 12. Definition of done

- [ ] `make sanity` passes (S1–S6) and the stamp exists
- [ ] `results.parquet` complete; row count equals the expected product
- [ ] H1–H4 verdicts produced with CIs and sign counts; deviations listed
- [ ] Fig 1–4 and both tables regenerated by one command
- [ ] Streamlit app passes D-1 to D-10 offline on the presentation laptop
- [ ] Backup notebook runs on Colab free tier
- [ ] README: install, reproduce, demo, license notes, limitations
- [ ] Two full rehearsals completed under 5 minutes
- [ ] No hyperparameter ever touched `tgt_test` (audit by grep and review)

---

## 13. Open decisions (default shown; override if you disagree)

| # | Question | Default |
|---|---|---|
| 1 | Include Puerto Rico in state pool? | No (50 states + DC only) |
| 2 | Pair aggregation when a target appears under two sources | Report per source, plus pooled average |
| 3 | Demo hosting | Local laptop only; optional Streamlit Community Cloud with cache-only mode |
| 4 | Report format | 6–8 page PDF built from Markdown/LaTeX |
| 5 | Mock cache for early UI work | Yes, generated from Day 4 sanity runs |

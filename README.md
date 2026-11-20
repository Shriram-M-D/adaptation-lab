# Adaptation Lab

**Adaptation or just sample efficiency?** A model trained on census data from one US state is
deployed in another. You can label *k* people in the new state. What is the best cheap way to use
them, and is a tabular foundation model (TabPFN) genuinely better at *combining* source and target
data than boosted trees (LightGBM), or just better at small datasets?

| | |
|---|---|
| Science | [`N1v2_PROPOSAL.md`](N1v2_PROPOSAL.md) |
| Engineering plan | [`PRD.md`](PRD.md) |
| Pre-registration (frozen before the grid) | [`PREREG.md`](PREREG.md) |
| Report | [`REPORT.md`](REPORT.md) |
| Demo script | [`DEMO.md`](DEMO.md) |

## Key results (14 target states, pre-registered)

| | Finding |
|---|---|
| TabPFN, naive pooling | Small but consistent positive transfer: TB **+0.0004** AUROC at k=32 (14/14 states), **+0.0029** at k=512 |
| TabPFN, domain flag | No reliable gain over naive pooling |
| LightGBM, weighting / flag / continued boosting | **Below source-only** at k ≤ 128 (TB −0.012 to −0.043); ≈ 0 at k=512 |
| Zero-label prior correction | Usually *raised* log-loss; no link to class-balance shift (Y\|X shift dominates) |
| Exploratory | LightGBM on all source rows beats every k-shot strategy in nearly every state |

All four pre-registered predictions were rejected; see [`REPORT.md`](REPORT.md).

## Quick start: the demo (no GPU, no internet)

The results cache (`results/demo_cache/`, ~a few MB) is committed, so the app runs straight away:

```bash
python -m venv .venv && .venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install streamlit plotly pandas pyarrow numpy scikit-learn pyyaml
python run.py app                                        # opens http://localhost:8501
```

Backup: `notebooks/00_walkthrough.ipynb` reads the same cache (runs on Colab free tier).

## Full reproduction

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124   # GPU build
pip install -r requirements.txt                         # exact pins: requirements.lock
python run.py data       # download + cache ACS 2018 (50 states) via folktables
python run.py pilot      # TabPFN timing pilot -> results/pilot_timing.json
python run.py tune       # freeze LightGBM params on CA src_val (already frozen in config.yaml)
python run.py sanity     # S1-S6 + unit tests; writes the stamp the grid requires
python run.py grid       # main grid, resumable (results/shards/ -> results/results.parquet)
python run.py analyze    # tables, figures, demo cache
python run.py stretch    # exploratory analyses (optional)
```

`python run.py all` chains data → sanity → grid → analyze. A `Makefile` mirrors the same targets.
Every result row carries the hash of `config.yaml` (`10c91be58dd2` for the reported results); the grid refuses to start unless the sanity
gate passed for that exact hash.

**Compute.** Measured on an RTX 3050 6 GB laptop GPU: ~10.6 s per 4.5k-row TabPFN pass, full
grid ran in ≈ 3.5 h. LightGBM arms take well under a second each. Split the grid across machines with
`python run.py grid CA` / `TX` / `NY` and copy the shards together.

## Repository layout

```
config.yaml          all settings (seed, sizes, k, LightGBM params, TabPFN settings)
run.py, Makefile     one-command entry points
src/                 data, splits, pairs, arms_tabpfn, arms_lgb, prior, metrics, stats, grid, sanity, pilot
tests/               unit tests (splits, metrics, EM correction, statistics)
analysis/            frames.py (tidy TB/AG frames), make_tables.py (H1-H4), make_figs.py, export_demo_cache.py
app/                 Streamlit demo: Story, Playground, Scoreboard, Label-Shift Lab
notebooks/           backup walkthrough notebook (+ generator script)
results/             results.parquet (single source of truth), tables/, demo_cache/, pilot & sanity records
```

## Licences and ethics

- **TabPFN:** `tabpfn` package 10.2.0 (code licence: Apache-2.0, per the package metadata) with
  the **TabPFN v2** classifier checkpoint `tabpfn-v2-classifier-finetuned-zk73skhh.ckpt`, which
  the package downloads from HuggingFace without gating. Newer weights (v2.5+) are gated behind a
  separate licence acceptance and were not used. The weights' licence is set on the HuggingFace
  model card, not in the package: read it before any non-research use. Cite Hollmann et al.,
  *Nature* 2025.
- **Data:** US Census ACS PUMS 2018 via `folktables` (Ding et al., NeurIPS 2021); public data.
- SEX and RAC1P are protected attributes. They are kept for comparability with the standard
  folktables feature set; this project makes **no fairness claims**.

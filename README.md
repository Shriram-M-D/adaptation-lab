# Adaptation Lab

**Adaptation or just sample efficiency?** How TabPFN and LightGBM use a few target-domain labels
under natural distribution shift (US census income, state → state).

- Science: [`N1v2_PROPOSAL.md`](N1v2_PROPOSAL.md) · Engineering plan: [`PRD.md`](PRD.md)

## Setup (Windows / Linux, Python 3.13)

```bash
python -m venv .venv && .venv/Scripts/activate        # Linux: source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt                        # exact pins: requirements.lock
python run.py data                                     # download + cache ACS 2018, all states
```

*(Work in progress: sections are filled in as each phase lands.)*

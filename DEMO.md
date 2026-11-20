# Five-minute demo script

Start: `python run.py app` → <http://localhost:8501>. Everything is served from
`results/demo_cache/`: no GPU and no network needed. Toggle **Guided tour** in the sidebar to
step through the script with Next/Back (it sets the pair and k for you).

| Time | Page | Say | Do |
|---|---|---|---|
| 0:00 | Story | "A model trained in California is deployed in another state. It gets worse. Red tiles = bigger drop." | Point at the tile map; flip Model between LightGBM and TabPFN |
| 0:45 | Story | "You can afford to label a few people there. Which way of using them wins?" | Scroll to beat 2; read the curves left to right (k = 32 → 512) |
| 1:15 | Playground | "Same data, every cheap strategy, both families. The dashed line is the score to beat: the better of source-only and target-only." | Show the dot plots |
| 2:15 | Playground | "Transfer benefit asks whether mixing actually beat that line. Green = real transfer, grey = no gain, red = mixing hurt." | Read the badges; move k to 128 |
| 3:00 | Playground | "Live:" | Press **Run it live** (LightGBM arms recompute in seconds; TabPFN only with a GPU; automatic cached fallback after 20 s) |
| 3:30 | Label-Shift Lab | "With zero labels you can still re-balance probabilities for the new state's share of high earners. It can never reorder people, so AUROC is unchanged: that's a built-in bug check." | Pick a pair; point at the ✅ AUROC-unchanged line and the histogram shift |
| 4:15 | Scoreboard | "We wrote the four hypotheses down before running anything. Here is what held and what didn't." | Walk the four cards, including any rejected ones |
| 4:45 | Scoreboard | "Limitations: one dataset family, one TabPFN version, a 4k source context, modest shifts." | Open the Limitations expander; close |

**Honesty guards worth mentioning if asked.** The default pair is the first kept pair from the
pre-registered random draw, not the most dramatic one. Takeaway sentences are generated from the
numbers, so a null result produces a null sentence. The negative control (target = held-out
source rows) is on the Scoreboard.

## Rehearsal checklist
- [ ] Run once with Wi-Fi off.
- [ ] Backup notebook `notebooks/00_walkthrough.ipynb` open in another tab.
- [ ] Static figures in `results/demo_cache/figs/` ready as slides.
- [ ] Display scaling checked at 1920×1080 and 1280×720; laptop on power.
- [ ] No "different config" warning at the top of the Story page (cache stamp matches).

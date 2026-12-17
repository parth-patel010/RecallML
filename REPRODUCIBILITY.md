# Reproducibility

## One command
`./run_all.sh` → data download + SHA-256 check → unit tests (40) → full 5-seed benchmark → tables/figures/LaTeX macros → paper PDF → `check_paper.py`. If `results/raw` exists it is moved to `results/raw_prev` first, and the new run is compared against it with `experiments/compare_runs.py`.

## Clean-rerun check (7 Dec 2026, IST)
The original full run (started 21:15, finished 21:56) was kept as `results/raw_run1`. I then ran `./run_all.sh` from a clean state: it deleted the results, summaries, generated tables and figures, and rebuilt everything (22:00 → 22:46 for the experiments).

| Check | Result |
|---|---|
| Rows | 2,080 vs 2,080; all keys common |
| Non-timing columns (33) | **Identical at tolerance 1e-4.** Strict tolerance 1e-9: all columns identical except `mia_loss_auc`, which differs by at most **1.45e-5** in 57 rows. All 57 are California Housing random-forest rows (all other metrics are identical; the cause is presumably floating-point summation order, which I did not isolate). |
| Timing columns | Not deterministic by nature. Median rerun/original: `seconds` 0.89, `retrain_seconds` 0.88, `speedup` 1.00, `train_seconds` 0.94. |
| Paper | Rebuilt from the rerun results; all gate counts are unchanged (`tab_gates.tex`); `check_paper.py` passed (59 macros used, all defined; 15 decimal literals, all design constants; 10 macros re-derived from the raw CSV). |
| Tests | `pytest`: 34 passed (step 2 of the rerun, and again afterwards) |
| Library versions | identical in both `meta.json` files (Python 3.13.5, NumPy 2.5.5, torch 2.14.1+cpu, scikit-learn 1.9.1); only the start/finish times differ |

Full comparison output: `results/compare_run1_vs_rerun.txt`.

## What this does *not* show
This is **our own** rerun on the same machine and library versions. It is not an independent reproduction (Acceptance Gate 1 still lacks one). Results may differ in the last digits on other CPUs or library versions; timings will differ.

## Note on the 8 Dec 2026 run (retain-only CMR preprocessing)
The full benchmark was rerun (2,260 rows = 2,080 + 180 new `retrain_indep_enc` rows) and compared with the 7 Dec results (`results/raw_prev`, not tracked) using `experiments/compare_runs.py` and `experiments/before_after.py` (output: `results/encoder_fix_before_after.csv`). Methods that do not use CMR's preprocessing (original, retrain, SISA, Newton, fine-tune, GA/GD/SCRUB, ...) reproduced the 7 Dec values, except where the run shared the machine with other jobs. MLP training is **not** bit-reproducible when CPU load differs: two MLP cells (Adult seed 0, Credit-Card seed 2) were re-executed on their own with the same code and spliced into `results/raw/main.csv` (the first drifted by up to 0.03 in some metrics under load; the second contained a single 167 s stalled retrain). Timing columns are wall-clock on a shared machine and moved by up to ~15% between runs; speed-up gate counts that depend on them can flip (Warm-start linear 7/8 -> 6/8).

## Hardened-path rerun (16 Dec 2026)

`results/raw_discrete/` is the full benchmark rerun with `--sampler discrete` (exact discrete Gaussian, public `random.Random` seeds; `run_all.sh` step 3b, ~35 min on 4 threads). Methods that never read the CMR releases reproduce `results/raw/` exactly for all linear rows; forest rows differ only in Housing loss-MIA AUC by ≤ 4e-6 (float rounding); MLP rows match except in the two cells (Adult seed 0, Credit-Card seed 2) that had been re-executed in isolation for `results/raw/` (see above). Comparison: paper Appendix C, `results/summary/discrete_benchmark.csv`.


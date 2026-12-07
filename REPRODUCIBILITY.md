# Reproducibility

## One command
`./run_all.sh` → data download + SHA-256 check → 34 unit tests → full 5-seed benchmark → tables/figures/LaTeX macros → paper PDF → `check_paper.py`. If `results/raw` exists it is moved to `results/raw_prev` first, and the new run is compared against it with `experiments/compare_runs.py`.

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

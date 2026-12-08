# Benchmark progress log

Append-only. Each entry records one benchmark run: date (IST), commit/config, scope, and headline gate status. Generated numbers live in `results/`; do not hand-edit past entries.

| Date (IST) | Config | Scope | Runs | Gates 1–3 | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | `configs/main.json` (5 seeds) | Adult, Credit-Card (OpenML 1597), California Housing × Linear/RF/MLP × 0.5/2/10%/cohort | 2,080 | G1 partial (no independent reproduction); G2 linear pass / MLP partial; G3 linear pass / MLP partial / RF fail (memory, cost not measured); G4–G5 not started | First full run; clean rerun of the whole pipeline checked, see REPRODUCIBILITY.md |
| 2026-12-08 | `configs/main.json` (5 seeds), code v0.2 | Same grid; CMR/RS-* retrain via retain-only encoder; +1 method (`retrain_indep_enc`) | 2,260 | G1 partial (no independent reproduction); G2 unchanged (CMR+retrain utility gate: linear 12/12, forest 12/12, MLP 11/12); G3 linear/MLP partial (timing noise flipped Warm-start 7/8 -> 6/8), RF fail; G4–G5 not started | Prop. 1 premise now met by the code for CMR+retrain; CMR LiRA-gap gate 10/12 -> 9/12 (forest, MLP); cohort benefit still not significant (0/9 better, 0/9 worse) |

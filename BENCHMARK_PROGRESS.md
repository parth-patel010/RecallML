# Benchmark progress log

Append-only. Each entry records one benchmark run: date (IST), commit/config, scope, and headline gate status. Generated numbers live in `results/`; do not hand-edit past entries.

| Date (IST) | Config | Scope | Runs | Gates 1–3 | Notes |
|---|---|---|---|---|---|
| 2026-12-07 | `configs/main.json` (5 seeds) | Adult, Credit-Card (OpenML 1597), California Housing × Linear/RF/MLP × 0.5/2/10%/cohort | 2,080 | G1 partial (no independent reproduction); G2 linear pass / MLP partial; G3 linear pass / MLP partial / RF fail (memory, cost not measured); G4–G5 not started | First full run; clean rerun of the whole pipeline checked, see REPRODUCIBILITY.md |

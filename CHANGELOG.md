# Changelog

## [0.1.0] – 2026-12-07
### Added
- Tabular engine: linear (Newton logistic / ridge), random forest, MLP. Unlearning methods: retrain, SISA, Newton removal, exact ridge downdate, warm start, retain fine-tune, gradient ascent, gradient difference and SCRUB-style.
- RecallSynth: random, Gaussian-copula and CMR (DP-aggregate exponential tilting) replacement generators, plus a gradient-matching ablation and a privacy audit.
- Verification: loss-threshold MIA, offline LiRA, reference and noise-floor comparison, assurance levels, example JSON report.
- Benchmark: 3 datasets, 3 families, 4 forget sets, 5 seeds; programmatic tables, figures and LaTeX macros; acceptance gates.
- Paper (LaTeX + PDF), novelty search, citation verification, pytest suite (34 tests), `run_all.sh`.

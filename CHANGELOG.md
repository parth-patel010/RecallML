# Changelog

## [0.2.0] – 2026-12-08
### Changed
- **CMR preprocessing is now independent of the forget set** (`recallml.synth.CMRArtifacts`): encoder (levels, mean, scale), target scaling, strata edges, copula marginals/correlations and clip bound B are all fit on the retain set only; the forget set is read only by the two Gaussian releases (`cmr_replacement`). CMR+retrain, RS-Copula+retrain and RS-Random+retrain are trained and evaluated through the retain-only encoder.
- Proposition 1 restated with explicit assumptions and a fuller proof (sensitivity case analysis, exact Gaussian-mechanism check at every epsilon used, post-processing). Limitations updated.
### Added
- `retrain_indep_enc` method (retrain with a retain-only encoder) in every cell; 2,260 benchmark rows.
- Tests: CMR artefacts byte-identical under replace-one (with a power check against the old pool-fit encoder), CMR output depends on F only through the DP releases, exact Gaussian delta at every epsilon (40 tests).
- `experiments/diff_numbers.py`, `experiments/before_after.py`, `results/encoder_fix_before_after.csv`; citations Balle & Wang 2018 and Mironov 2012 (verified).
- Benchmark numbers moved only slightly; see IMPROVEMENT_LOG.md.

## [0.1.0] – 2026-12-07
### Added
- Tabular engine: linear (Newton logistic / ridge), random forest, MLP. Unlearning methods: retrain, SISA, Newton removal, exact ridge downdate, warm start, retain fine-tune, gradient ascent, gradient difference and SCRUB-style.
- RecallSynth: random, Gaussian-copula and CMR (DP-aggregate exponential tilting) replacement generators, plus a gradient-matching ablation and a privacy audit.
- Verification: loss-threshold MIA, offline LiRA, reference and noise-floor comparison, assurance levels, example JSON report.
- Benchmark: 3 datasets, 3 families, 4 forget sets, 5 seeds; programmatic tables, figures and LaTeX macros; acceptance gates.
- Paper (LaTeX + PDF), novelty search, citation verification, pytest suite (34 tests), `run_all.sh`.

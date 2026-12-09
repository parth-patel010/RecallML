# Changelog

## [0.2.1] – 2026-12-09
### Fixed
- `clip_rows`: rows with a non-finite feature now map to the zero vector, so the per-record norm bound (and Proposition 1's sensitivity) holds for every input. `forget_aggregates`: stratum indices outside {0..K-1} (e.g. binary labels not in {0,1}) are rejected before any noise is drawn. No benchmark output changed (byte-identical CMR outputs on all three datasets).
### Added
- Line-by-line audit of Proposition 1 (`proposition-audit.md`, paper appendix) and an external-review packet (`review-packet/`, incl. PDF and an independent delta verifier).
- Joint accounting of the two releases as one Gaussian mechanism (`cmr_joint_mu`, `cmr_joint_delta`, `cmr_joint_epsilon`; paper macros `\RDpjoint*`): (0.94, 1e-5) at eps = 1 per release.
- `tests/test_prop1_sensitivity.py` (14 tests; 54 total): sensitivity property test on random adjacent pairs, noise scales, clip semantics, domain checks, accounting vs mpmath.
- Citation: Casacuberta et al., CCS 2022 (verified).
### Changed
- Proposition 1 statement: one request, secret randomness, label domain stated; proof step (i) rewritten; abstract and limitations scoped to ideal sampling and exact arithmetic.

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

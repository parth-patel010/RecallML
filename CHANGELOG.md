# Changelog

## [0.2.3] – 2026-12-16
### Audit: hardened discrete-Gaussian path, end to end (started 15 Dec, completed 16 Dec)
- **Certified variances** (`dgauss.calibrated_variance`, `synth.discrete_variances`): the discrete noise variances are now rational upper bounds on the *real* 2c² and (2Mc)². Before, the float values were rounded up, and the sum-release variance was below the real one by a relative ~1e-16 at the benchmark's parameters.
- **Overflow and parameter guards** (`synth.integer_rows`, `integer_query`): 1 ≤ grid_bits ≤ 24, normal grid step, int64 bounds on d and |F|. With extreme public parameters the old "exact" integer norm check could wrap around and pass unbounded rows. `integer_query` now checks the stratum range itself.
- **Input handling on the hardened path**: an overflow-free clip (`_clip_rows_safe`, no data-dependent floating-point warnings); |frame_F| = |y_F| = n_f is checked; binary labels must be exactly 0/1 (previously truncated); the integer query uses a fixed-shape scatter-add.
- **Claims weakened**: the hardened path's zCDP bound implies Proposition 1's (2ε, 2δ) only for ε ≤ 27.7 per release at δ = 1e-5. This corrects the 0.2.2 entry, which said it "implies Proposition 1's (2 eps, 2 delta)" without qualification; it does hold for every ε used. The timing caveat is now precise: the accepted round's work grows with |noise|, and a timing attack of this kind has been demonstrated (Jin et al., IEEE S&P 2022).
- **Citations**: CKS theorem numbers now follow the cited JPC version (Thm 2.13, Cor 2.12; arXiv v6 Thm 14, Cor 13). The bib title is corrected to "The Discrete Gaussian for Differential Privacy". New: Jin, McMurtry, Rubinstein & Ohrimenko, IEEE S&P 2022 (verified via Crossref DOI 10.1109/SP46214.2022.9833672 and arXiv:2112.05307).
- **Tests**: `tests/test_discrete_path_audit.py` (69 tests; suite 88 → 157). It covers sampler goodness of fit against the exact pmf (8 variances, tails, KS at large variance), the building blocks against their exact laws, certified variances against 60-digit mpmath, adversarial grid-snap rows (ties, negatives, norm exactly B, ±1e308, NaN/inf), exact sensitivity in grid units on adversarial and random adjacent pairs, public-parameter guards, no warnings, floats only after noise, the ledger charge before the first draw and ≥ the exact ρ, and the range of the Proposition 1 implication.
### Benchmark on the hardened path
- `run_experiments.py --sampler discrete` (and `run_all.sh` step 3b) reruns the whole benchmark with exact discrete Gaussian noise (public seeds): `results/raw_discrete/` (2,260 rows). `analyze.py` writes `results/summary/discrete_benchmark.csv`, `paper/generated/tab_discrete_bench.tex` and `\RDbm*` / `\RHd*` macros (188 new). The paper has a new Appendix C, "End-to-end audit of the hardened path".
- Result: CMR+retrain discrete vs float differs by at most 0.23 pp in utility (no 95% CI excludes zero in 36 cells) and 0.016 in LiRA AUC (3 of 36 cells). This is indistinguishable from re-drawing the post-processing randomness. 4 cell-gates flip to pass and 2 to fail.
### Changed numbers
- Main-table numbers: none (the float run `results/raw/main.csv` is unchanged).
- Sampler comparison (`results/raw/discrete_sampler.csv`, regenerated with the certified variances): max |Δutility| 0.04 → 0.06 pp (0 of 6 cells significant, unchanged); median discrete release time 3.1 → 3.5 ms; max 15.1 → 30.3 ms (wall-clock on a shared machine).
- `check_paper.py` ignores citation locators (e.g. `[Thm.~2.13]`) in its decimal scan.

## [0.2.2] – 2026-12-15
### Added
- **Repeated-request privacy accounting** (`recallml/accounting.py`): per-request zCDP cost of a CMR request (rho = mu^2/2, m^2 rho for a subject with m records in F); lifetime epsilon after k requests by basic composition, advanced composition (Dwork-Rothblum-Vadhan 2010), zCDP with the Bun-Steinke 2016 and Canonne-Kamath-Steinke 2022 conversions, and the exact Gaussian-DP curve (Dong-Roth-Su 2022, ideal sampler only).
- **Budget ledger** `PrivacyLedger`: per-individual or dataset-wide lifetime zCDP budget; charges before any noise is drawn, never refunds (retries count), refuses over-budget requests (routed to full retraining) or flags them; atomic JSON persistence. `accounted_cmr_replacement` wraps CMR with the ledger.
- **Hardened release path** (`sampler="discrete"`): exact discrete Gaussian sampler (`recallml/dgauss.py`, CKS Algorithms 1-3, integer/rational arithmetic, OS CSPRNG) and integer aggregates on a public grid with an exact integer norm check (`synth.integer_rows`). Same mu, so the same zCDP cost; implies Proposition 1's (2 eps, 2 delta).
- `experiments/privacy_accounting.py` (accounting tables; float vs discrete sampler comparison, 60 rows); `paper/generated/tab_accounting.tex`; 73 new macros (no existing macro changed); `run_all.sh` runs it.
- `tests/test_accounting.py` (34 tests; 88 total).
- Paper: Corollary 1 (lifetime guarantee under the ledger), lifetime-epsilon table, hardened-sampler paragraph; abstract, limitations and audit appendix updated. Review packet: per-request vs lifetime decision, Corollary L, assumptions A19-A25, known gaps, reviewer question 11; PDF rebuilt.
- Citations (verified via Crossref DOIs): Dwork, Rothblum & Vadhan (FOCS 2010); Bun & Steinke (TCC 2016); Dong, Roth & Su (JRSSB 2022); Canonne, Kamath & Steinke (JPC 2022, arXiv:2004.00010).
### Unchanged
- All benchmark numbers (2,260 rows). The benchmark still uses the floating-point sampler; the default code path is byte-identical (tested).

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

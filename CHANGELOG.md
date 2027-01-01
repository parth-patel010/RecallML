# Changelog

## [Unreleased]
### Added
- `recallml repair-store`: rebuilds a Chroma or LanceDB store without the deleted records, compares the copy with the original and audits it. The original is never changed.
- `recallml audit-answers`: does a running system still say deleted records? Compares its answers, in one or several wordings, with those from before the deletion and with a system that never had them.
- `benchmarks/rag_deletion`: databases with 1%, 10% and 30% of the records deleted, three random picks each, and after a rebuild. Second GPU round (`run_gpu2.sh`, not run yet): new models, real news articles, models up to 8B, relearning and rewording attacks, a complete system.
- `recallml audit-joint`: one verdict for a deletion that has to reach a language model and the vector stores that hold the same records. Clean only if every part is clean; the model's statistical tests share one 5% false-alarm budget.
- A missed-records test (exact, hypergeometric) in joint audits: finds a small part of the records that a deletion missed, which hardly moves the average. On retrained SmolLM2-360M models it found 5% missed records in 66 of 66 audits, where the usual test found none; the first version also raised false alarms in 9 of 100, above the 5% target. With a reference it now needs a second, one-sided test to agree: 2 of 100 on the same models, not yet confirmed on new ones, and fewer finds when only 1% was missed (9 instead of 26 of 66).
- `benchmarks/rag_deletion`: does a deletion reach every part of a RAG system? TOFU records in five vector databases and in language models. Four of five databases kept every deleted vector on disk after a normal delete. Of 204 published unlearned Llama 3.2 1B models, 133 (65%) clearly still knew the deleted records.
- `Dockerfile`, `docker/run.sh` (no network, read-only, no capabilities) and `docker/smoke_test.sh`: audits in your own infrastructure, for models, vector stores and, with `EXTRAS=llm`, language models.
- `validate_llm.py --seeds N` repeats the check with independent data to measure error rates and can be resumed; `examples/gpu_validation.sh` runs it on a GPU server.
- `examples/validate_llm.py` and a Colab notebook: check `audit-llm` on a pretrained model with known answers. First run (SmolLM2-135M, Colab T4): 8 of 9 verdicts right, 1 inconclusive, 0 wrong.
- A test that audits open no network connections.
### Changed
- `audit-llm` extracts secrets in batches with a cache instead of one at a time, and ignores generation settings shipped with a model (repetition penalty, stop tokens), which could hide a memorised secret. Models are audited in 32-bit precision by default (`--precision stored` for large ones): in 16-bit, rounding decided borderline extractions. On SmolLM2-135M with 40 planted secrets, batched and one-at-a-time decoding then agree on every one.
- Paper: the LLM section, until now only a protocol, reports the RAG deletion benchmark (numbers from `experiments/rag_numbers.py`). Also new: the audit tool, three closely related papers, a section on what is still open, acknowledgements.
- `audit-llm` with real records and a reference: extra completions compared with the reference now need an exact test before they count as a leak. One lucky completion used to be enough.
- `audit-store` searches for thousands of records in about the time it needs for one: a scan that had not finished after 9 minutes now takes 4 seconds.
### Fixed
- `audit-store` no longer reports a deleted text because of wording that a live record shares, and no longer crashes on files of a few bytes.
- `fetch_data.sh` creates `data/`, so it (and `run_all.sh`) works on a fresh clone.
- README install line covers everything the test suite imports; it lacked `mpmath` and, since 0.3.0, `cryptography`.

## [0.3.0] – 2026-12-26
### Deletion audit SDK and CLI
- **`recallml` package and command** (`pyproject.toml`, `recallml/cli.py`): `keygen`, `audit`, `audit-llm`, `canaries`, `audit-store`, `verify`, `gate`. Runs offline; PyTorch is needed only for PyTorch and language models.
- **Model audit** (`recallml/audit/model.py`): loss, online LiRA and before/after difference attacks on any scikit-learn estimator, or any other model through an adapter file, against a retrained reference and noise-floor models.
- **Verdict rule** (`recallml/audit/decision.py`): paired DeLong intervals on the AUC gap to the reference. `no_detectable_leakage` requires that the same attack detected the data before the deletion; otherwise the result is `inconclusive`. `examples/calibrate_verdicts.py`: 0 of 240 failed deletions passed, 1 of 120 honest ones flagged, 106 of 120 honest ones inconclusive (small synthetic forests, 20 to 200 deleted records).
- **Language-model probes** (`recallml/audit/llm.py`): canary generator, secret likelihood, greedy extraction; Hugging Face models and LoRA adapters from local disk.
- **Vector-store check** (`recallml/audit/store.py`): scans store files for deleted vectors and text, with live records as a positive control.
- **Certificates** (`recallml/audit/certificate.py`): Ed25519-signed, hash-linked JSON plus a readable report; **CI gate** and `action.yml`.
- 35 new tests (212 in total). `docs/audit-guide.md`.
### Changed
- `per_example_loss` moved from `recallml/models.py` to `recallml/metrics.py` (still importable from `models`), so the attacks no longer import PyTorch. No research result changes.
- `__version__` was still 0.2.3 in v0.2.5; it is now 0.3.0. README limitations updated: they still said that no difference attacks were tested.

## [0.2.5] – 2026-12-22
### Controlled 20-seed cohort-type study and tilt-strength ablation
- **Cohort selectors** (`recallml/splits.py`): `random`, `label_skewed`, `feature_skewed`, `geo_clustered` with matched |F| = 5% of the pool; geographic cohorts only on California Housing (raises if lat/lon are absent).
- **Ablation knobs** (`recallml/synth.py`): `tilt_strength` (α) and `use_forget_counts`; defaults reproduce Algorithm 1 exactly.
- **Study runner and analysis**: `experiments/run_cohort_study.py` (20 seeds, discrete sampler, 4,800 fits in `results/raw_cohort/`), `experiments/cohort_analysis.py` and `recallml/cohort_stats.py` (paired t and bootstrap CIs, d_z, Wilcoxon, Holm, MDE₈₀) → `results/summary/cohort_study.csv`, `cohort_ablation.csv`, `figures/cohort_study.{pdf,png}`, `figures/tilt_ablation.{pdf,png}`, `paper/generated/tab_cohort_{study,ablation}.tex`, 543 new `\RCoh*` macros. `run_all.sh` gains the cohort step (`SKIP_COHORT=1`).
- **Findings**: CMR beats retain-only copula in 3/30 cells (all linear: Credit-Card feature-skewed +0.144 pp, Housing label-skewed +0.100 pp, Credit-Card label-skewed +0.025 pp) and loses in 3/30 (Housing feature-skewed linear −0.755 pp, Adult random MLP −0.284 pp, Housing random linear −0.068 pp); 0 wins on forests/MLPs; mean Δ −0.10 pp. Versus retrain, CMR wins 2 / loses 6; copula wins 0 / loses 8 (all Housing). The tilt ablation shows label-skewed linear gains are mostly from DP stratum-count allocation (α=0), while exponential tilting causes out-of-support degradation on feature-skewed Housing (−0.76 pp linear, −2.20 pp MLP, persisting without DP noise). No broad CMR cohort-utility advantage is established.
- **Paper, tests**: new Appendix E; Abstract, Results, Limitations updated. 8 new tests (`tests/test_cohort_study.py`, total 177 passing). Paper 29 pages.

## [0.2.4] – 2026-12-19
### Stronger verification attacks: 64-shadow online LiRA and before/after difference attacks (started 17 Dec, completed 19 Dec)
- **Online LiRA (64 shadows, balanced 32 IN / 32 OUT)** (`recallml/mia.py`, `experiments/strong_attacks.py`): adds `OnlineLiRA` and `balanced_inclusion` (per-example Gaussian fits to IN and OUT logit-scaled confidences with SD floor `1e-3`, plus 32-OUT offline score and TPR at 1% and 0.1% FPR).
- **Before/after difference (update-leakage) attack** (`recallml/mia.py:difference_attack`): gives the adversary black-box queries to the model before and after unlearning (Chen et al., CCS 2021), scoring raw confidence drops and shadow-calibrated online-LiRA LLR drops.
- **Full-grid evaluation (`results/raw_attacks/attacks.csv`, 1,360 runs)**: covers all 3 datasets × 3 families × 4 forget sets × 5 seeds. Re-derived 8-shadow offline LiRA matches `results/raw/main.csv` to `<= 1e-9` on 1,335/1,360 rows (460/460 linear, 300/300 forest, 575/600 MLP; max abs diff 0.021).
- **Headline findings**:
  - Original-model AUC at 2% random deletion rises from 0.847 (8-shadow offline) to **0.954** (64-shadow online, TPR@1% FPR up to 56.4%) on random forests and from 0.545 to **0.581** (TPR@1% FPR up to 4.1%) on MLPs; linear models remain near chance (0.502–0.520). Full retrain stays at chance in 36/36 cells (0/36 significantly above 0.5).
  - Under the 0.05 LiRA-gap gate, approximate MLP methods drop sharply (retain fine-tuning **8/12 → 4/12**, CMR fast **7/12 → 5/12**), while retrain-based methods tighten against the noise floor (retrain other-seed forest 10→12, MLP 9→11; **CMR+retrain** forest **9→12/12**, MLP **9/12**, linear **10/12**).
  - Under the before/after difference attack, **even exact full retraining leaks deletion history in 17/36 cells** (forest 11/12, calibrated AUC 0.536–0.824, TPR@1% FPR up to 23.2%; MLP 3/12, up to 0.561; linear 3/12, up to 0.539). **CMR+retrain** matches retrain's profile rather than amplifying leakage (forest 0.545–0.821, MLP 0.494–0.574, linear 0.481–0.534). Under-unlearning methods (fine-tune, SCRUB) have low difference-attack AUC only because they barely change the model on $F$; difference attacks must be read jointly with post-unlearning online LiRA.
- **Paper, tests, checks**: updated main text (Abstract, Intro, Framework, Related Work, Setup, headline subsection in Results, Limitations), added Appendix D (`tab_attacks_gates.tex`, `tab_attacks_diff.tex`), added 12 unit tests (`tests/test_strong_attacks.py`, total 169 passing), added spot checks to `experiments/check_paper.py`, wired `run_all.sh` (`SKIP_ATTACKS=1` to skip), and verified `chen2021unlearning` in `paper/refcheck/verification.csv`.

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

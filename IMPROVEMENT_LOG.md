# Improvement log

Append-only, newest last. Each entry: what changed, why, and before/after numbers (all from the results CSVs).

## 8 Dec 2026 (IST) — CMR's preprocessing made independent of the forget set (priority 1)

**Why.** Proposition 1 (the (2ε, 2δ) per-individual DP bound for RecallSynth-CMR) is a post-processing argument: F may influence the output only through the two Gaussian releases. In commit `c8f872e` the encoder (one-hot levels, mean/scale) was fit on the whole training pool, which includes F, and the clip bound B and the target scaling were derived from it. So the premise of the proposition was not met by the experiments, and the paper said so only in a caveat.

**What changed**
- `recallml/synth.py`: new `CMRArtifacts` fits every preprocessing artefact of the formal path on the retain set R only: encoder, target standardisation (regression), stratification edges, copula marginals/correlations, clip bound B. New `cmr_replacement` reads F in exactly one place (`forget_aggregates`) and returns raw-space replacement records. New `gaussian_exact_delta` (exact Gaussian-mechanism δ, Balle & Wang 2018).
- `experiments/run_experiments.py`: CMR, RS-Copula and RS-Random **retrain** models are trained and evaluated through the retain-only encoder. The "fast" variants and the leaky gradient-matching ablation still start from the original model and use the pool encoder (behavioural evidence only, by design). New reference row `retrain_indep_enc` = full retrain with the retain-only encoder (180 new rows; 2,260 total).
- Tests (40 pass, was 34): (1) CMR artefacts are byte-identical (SHA-256 digest) when one forget record is replaced by an outlier with an unseen category, for binary and regression tasks, plus a power check that the old pool-fit encoder does change; (2) with the DP releases replaced by a constant, CMR's output is byte-identical for F and F'; (3) the exact Gaussian δ is ≤ 1e-5 at every ε in the config (0.25, 1, 4).
- Paper: method (retain-only artefacts defined; algorithm updated), Proposition 1 restated with explicit assumptions and a full proof (sensitivity case analysis incl. the different-stratum case; per-release check of the classic Gaussian calibration, which is textbook-proved only for ε < 1, with exact δ ≈ 4.1e-8 at ε=1, 7.1e-9 at 0.25, 6.8e-7 at 4; composition; post-processing), "how the code meets the assumptions" paragraph, floating-point sampler caveat (Mironov 2012), limitations, setup, appendix test list, and a results paragraph on the encoder effect. Two citations added and verified (Balle & Wang 2018; Mironov 2012).

**Does Proposition 1 now hold as stated?** For CMR+retrain: yes, as a statement about the mathematical mechanism, because every artefact it conditions on is now a function of R only and the tests check that. It was **not** weakened, but the assumptions are now explicit: conditional on R and |F| (public), ideal Gaussian sampler (our float sampler is not hardened), retain-only artefacts, replace-one adjacency. It does **not** cover CMR fast (starts from the original model, which saw F), and the paper still says aggregate information about F is retained by design.

**Numbers that moved (7 Dec → 8 Dec), full table in `results/encoder_fix_before_after.csv`**
- Only RecallSynth rows changed materially. Original, retrain, SISA, Newton, GA/GD/SCRUB/fine-tune reproduced the 7 Dec values, except two MLP cells re-executed under quieter load (see REPRODUCIBILITY.md).
- Retain-only-encoder retrain vs pool-encoder reference (36 cells): max |Δutility| 0.12 pp, max |ΔLiRA AUC| 0.009; paired CI excludes zero for utility in 2/36 cells. So the encoder change is small.
- CMR+retrain (all configs, means over cells; mean |change| / max |change|): utility 0.04 / 0.21 pp, LiRA AUC 0.0035 / 0.021, loss-MIA AUC 0.0016 / 0.0075, cohort accuracy 0.15 / 1.0 pp (cohort RMSE for Housing in the CSV), agreement with reference 0.05 / 0.45 pp. No systematic direction (mean signed change ≈ 0).
- CMR+retrain at 2% random deletion (utility %, LiRA AUC): Adult linear 85.904 → 85.908, 0.499 → 0.498; Adult MLP 85.000 → 84.960, 0.485 → 0.486; Credit-Card MLP 99.603 → 99.587, 0.502 → 0.505; Housing MLP R² 78.687 → 78.846, 0.512 → 0.505.
- Cohort: Credit-Card forest (largest point estimate) unchanged (cohort accuracy ref → CMR 99.3%); Adult MLP CMR vs RS-Copula cohort difference +1.6±5.7 → +0.2±1.9 pp; paired cohort cells where CMR+retrain is significantly better / worse than retrain: 0 / 0 (unchanged; the cohort benefit is still **not established**).
- Gates (CMR+retrain): utility gate 12/12 linear, 12/12 forest, 11/12 MLP (unchanged); LiRA-gap gate linear 10/12 (same), forest 10/12 → 9/12, MLP 10/12 → 9/12. The flipped cells are at the ±0.05 edge, where the CI half-width moved (e.g. Adult forest cohort 0.036 → 0.045), so I read them as noise, not a regression caused by the fix. Other flips: Adult MLP 10% (CMR util gate True → False; RS-Copula False → True) and Adult MLP cohort (CMR False → True) — all within CI noise.
- Timing-based numbers moved because the box was shared with other jobs (wall-clock): Newton speed-up Adult 7.6 → 6.7×, Housing exact suff-stat 6.7 → 5.7×, fine-tune speed-up range 7.6–11.7 → 9.1–11.0×, linear warm-start speed gate 7/8 → 6/8, max retrain 3.5 → 4.0 s. These are not effects of the code change.

**Regressions / negative results.** CMR+retrain's LiRA-gap gate count fell by one cell for forest and MLP (above; noise-level). MLP training is not bit-reproducible under different CPU load, which weakens the "reproduces to 1e-4" claim for MLP rows; documented in REPRODUCIBILITY.md. CMR's cohort-utility benefit remains unproven.

**What remains from this item.** The other methods (retrain reference, Newton, SISA...) still use the pool encoder; that is intentional for comparability, bounded by the `retrain_indep_enc` row. A hardened (e.g. discrete Gaussian) DP sampler is not implemented. Public-schema encoders (fixed levels) are not needed now but would also allow encoder reuse across requests.

**Next (from the priority list).** (2) line-by-line audit of Proposition 1 beyond this pass (e.g. composition across repeated requests), (3) cohort-type experiments, (4) stronger attacks, (5) larger datasets, (6) independent reproduction.

## 9 Dec 2026 (IST) — Line-by-line audit of Proposition 1 for an external reviewer (priority 1)

**Why.** Proposition 1 is the paper's only formal claim. Before sending it to an outside reviewer, every step (sensitivity, calibration, composition, post-processing) needed to be re-derived and checked against what the code actually does.

**What the audit found** (full write-up: `proposition-audit.md`; paper: new Appendix "Audit of Proposition 1")
- **Sensitivity is correct and matches the code.** Count √2 (cross-stratum move: both counts change), sum 2B in Frobenius norm (same stratum: ≤ 2B; cross-stratum: two rows, ≤ √2B). The clip is a per-record L2 clip of the whole φ vector (incl. the standardised target for regression; for binary tasks the label enters only via the stratum). σ uses the right Δ for each release. Strata use retain-only edges. Nothing reads F outside the query input of `forget_aggregates`. Clamping, the uniform fallback, allocation, skipping strata with no retain generator, shrinkage and tilt are post-processing.
- **Two input-domain gaps, fixed in code** (`recallml/synth.py`): (G1) a non-finite feature made the clipped row and Σ NaN, so the norm bound failed for such inputs; `clip_rows` now maps such rows to 0. (G2) a binary label outside {0,1} silently enlarged the count vector; `forget_aggregates` now raises before drawing noise. **Neither changes any output**: old and new `cmr_replacement` give byte-identical replacement sets on Adult, Housing and Credit-Card (ε = 1 and exact aggregates), because the data are finite with 0/1 labels. So no experiment was rerun and **no benchmark number moved** (no BENCHMARK_PROGRESS row).
- **Exact δ values in the paper verified independently** with three routes (mpmath closed form at 50 digits, numerical integration of the privacy-loss variable, Google `dp_accounting` 0.7.0 PLD): 7.1e-9 (ε = 0.25), 4.1e-8 (ε = 1), 6.8e-7 (ε = 4); all agree to ≥ 7 digits (`review-packet/verify_delta.py`, output saved).
- **Composition.** (2ε, 2δ) by basic composition holds. A tighter joint analysis (both releases as one Gaussian mechanism; whitened sensitivity √(3/2)/c, independent of B) gives **(0.94, 1e-5)** at ε = 1 per release (0.21 at 0.25; 4.43 at 4), with exact δ at 2ε of 1.1e-16. Added to the paper as a remark (generated macros `\RDpjoint*`); the headline stays (2ε, 2δ).
- **Weakened / made explicit in the statement.** "Seeds chosen independently of F" was necessary but not sufficient: the proposition now requires secret randomness, and the paper says the benchmark's public seeds make our runs evaluations of the mechanism, not private releases. Statement now says "one request", gives the label domain, and allows non-finite features. Added the floating-point summation caveat (Casacuberta et al., CCS 2022, verified via Crossref DOI 10.1145/3548606.3560708) next to the Mironov sampler caveat. The paper now says explicitly that the byte-identical tests are regression tests, not a proof of DP. Abstract: "(2ε,2δ) … per deletion request and under stated assumptions (ideal Gaussian sampling and exact arithmetic)".
- Also documented (not changed): ablation variants share one RNG stream after the main CMR variant, so they are not independent releases of each other (each would be deployed alone); strata without a retain generator make |S| < |F| possible.

**Other changes.** New `cmr_joint_mu`, `cmr_joint_delta`, `cmr_joint_epsilon`; `experiments/analyze.py` emits 9 new macros (no existing macro changed: `numbers.tex` diff is additions only). Tests 40 → 54 (`tests/test_prop1_sensitivity.py`: property test over 400 random adjacent pairs per task incl. cross-stratum, clipped outliers, unseen categories and NaN features; tightness; clip semantics; domain fixes; noise scales and data-independent shapes; retain-only edges; exact δ and joint accounting vs mpmath). External-review packet in `review-packet/` (README, statement, step-numbered proof, assumptions→code→test map, code pointers, known gaps, 10 reviewer questions, PDF). check_paper passes; paper recompiles (21 pages).

**Before / after numbers.** All benchmark numbers unchanged (2,260 rows; same CSVs). New numbers only: joint accounting (above).

**What remains.** (1) Composition across repeated deletion requests / lifetime budget (next audit item). (2) Hardened sampler (discrete Gaussian) and a float-safe bounded sum (G-FP1, G-FP2 in `review-packet/known-gaps.md`). (3) Secret-entropy noise path for deployments (benchmark keeps public seeds). (4) Optionally separate RNG streams per CMR variant (would change ablation outputs; needs a rerun). (5) Send the packet to an external reviewer (not done; needs Parth's choice of reviewer). Then the rest of the priority list: cohort-type experiments, stronger attacks, larger datasets, independent reproduction.


## 15 Dec 2026 (IST) — Repeated-request privacy accounting, budget ledger, hardened sampler (priority 2)

**Why.** Proposition 1 covers one deletion request. A record can be read by several CMR releases (re-submission, retries with fresh noise, overlapping cohort requests against one snapshot, one person with several rows), and those releases compose. The paper said only "repeated requests compose; not analysed", and the review packet listed it as gap G-S1. The Mironov floating-point sampler caveat (G-FP1) and the float-summation caveat (G-FP2) were also open.

**Decision: per request vs lifetime.** Proposition 1 stays a per-request statement (unchanged proof). The guarantee we state for deployment is **per individual, over their lifetime, and only under the budget ledger** (paper Corollary 1; review-packet/statement.md Corollary L). Conditions: the ledger runs with policy "refuse", is trusted and single-writer; subject ids link all of a person's records (otherwise use the dataset-wide account); a deleted subject appears in no later retain set; artefacts released before the subject's request are outside the statement. Without the ledger nothing beyond one request is claimed.

**What changed**
- `recallml/accounting.py`: one CMR request is one Gaussian mechanism with mu = sqrt(3/2)/c, so rho = mu^2/2 zCDP (0.0320 at eps = 1 per release; m^2 rho for m records of one subject). Accountants: basic, advanced (DRV 2010), zCDP (Bun-Steinke / CKS Cor 13 conversions), exact GDP. `PrivacyLedger` (individual or dataset scope; refuse -> route to full retraining, or flag; charge before noise; no refunds; atomic JSON). `accounted_cmr_replacement`.
- `recallml/dgauss.py` + `synth.integer_rows` / `_forget_aggregates_discrete`: exact discrete Gaussian (CKS Algorithms 1-3) from the OS CSPRNG; clipped rows snapped to the grid B/2^16 with an exact integer norm check, integer sums (sensitivity <= 2M, no float error); variances rounded up to rationals. Same mu, so rho-zCDP by CKS Thm 14, which implies (2 eps, 2 delta) at every eps used (tested). Opt-in (`sampler="discrete"`); the benchmark keeps the float sampler, so the ideal-sampler caveat still applies to benchmark numbers.
- `experiments/privacy_accounting.py`, `experiments/analyze.py` (macros RAcc*, RDs*, table `tab_accounting.tex`), paper (Corollary 1, table, hardened-sampler paragraph, abstract, limitations, appendix), review packet (statement, assumptions A19-A25, known gaps G-S1/G-FP1/G-FP2/G-R1/G-L1, code pointers, question 11, PDF), `run_all.sh`.
- Tests 54 -> 88 (`tests/test_accounting.py`: accountants vs mpmath closed forms; ledger refusal/flag/exact budget/retries/duplicates/dataset scope/persistence/charge-before-noise; discrete sampler pmf chi-square and moments; integer-release sensitivity on 200 random adjacent pairs in exact integer arithmetic; default float path byte-identical).

**Numbers (new; eps = 1 per release, delta = 1e-5, lifetime delta = 1e-5).** Lifetime eps after k requests reading the same record: k = 1: basic 2.0, zCDP/CKS 1.02, exact GDP 0.94; k = 10: basic 20, advanced 158, zCDP/BS 4.16, zCDP/CKS (ledger) 3.66, exact GDP 3.38; k = 100: basic 200, zCDP/CKS 14.33, exact GDP 13.39. Advanced composition is worse than basic at this per-request eps. Ledger admits per subject: lifetime eps 4 -> 11 requests at eps 1 per release (186 at 0.25, 0 at 4; 2 if the subject has two records per request); lifetime eps 8 -> 38; lifetime eps 1 -> 0 at eps 1 (one request alone costs 1.02 under the zCDP conversion), 15 at 0.25.
Discrete vs float sampler, CMR+retrain, linear models, 3 datasets x {2% random, cohort} x 5 seeds (6 cells): max |mean utility difference| 0.04 pp; 95% CI excludes zero in 0 of 6 cells. Release time median 3.1 ms discrete vs 0.5 ms float (max 15.1 ms). Public seeds: these evaluate the sampler; they are not private releases.

**Before / after.** No benchmark number changed: 2,260 rows, same CSVs; `numbers.tex` diff is additions only (73 macros, 4,677 -> 4,750, 0 changed). So no BENCHMARK_PROGRESS row. check_paper passes; paper recompiles (22 pages, was 21); review-packet PDF rebuilt (15 pages).

**Negative / honest notes.** The ledger's zCDP accounting is looser than the exact Gaussian curve (3.66 vs 3.38 after 10 requests); kept because it also covers the discrete sampler. A lifetime budget of eps = 1 admits no request at the benchmark's eps = 1 per release. The ledger has no locking and is not tamper-proof; identity linkage is the operator's responsibility. The benchmark itself still uses public seeds and the float sampler.

**What remains.** External reviewer for the packet (needs Parth's choice); ledger concurrency/tamper-evidence (e.g. append-only signed log) if this goes to production; optionally run the full benchmark on the discrete path; then priority 3 (stronger membership and difference attacks), 4 (cohort-type experiments), 5 (TOFU/MUSE LLM benchmarks), 6 (independent reproduction).

## 16 Dec 2026 (IST) — End-to-end audit of the hardened discrete-Gaussian path completed; full benchmark rerun on it (v0.2.3)

**Why.** Priority item 0. The 15 Dec run started this audit but was cut off before committing. Its uncommitted work was reviewed line by line today against the code and both versions of Canonne–Kamath–Steinke (arXiv:2004.00010v6 and the JPC 2022 PDF), then corrected and completed. The question was whether the discrete Gaussian's guarantee holds for the whole path: raw forget records → clip → grid → integer sums → noise → floats → tilted replacement data. It should not hold only inside the sampler.

**Kept from 15 Dec (verified correct):**
- certified rational variances (`dgauss.calibrated_variance`);
- the overflow-free clip and the warnings suppression;
- the int64/grid parameter guards;
- the |F| = n_f check;
- rejection of binary labels that are not exactly 0/1 on the hardened path;
- the fixed-shape integer query;
- the precise timing caveat;
- 58 audit tests.

**Wrong or incomplete in the 15 Dec work, fixed today:**
1. The proposition audit (§10.5) and the paper said the full benchmark had been rerun on the hardened path. It had not been; no output existed. The paper also referenced an appendix that did not exist. Both now exist (below).
2. **Claim weakened.** "μ²/2-zCDP implies Proposition 1's (2ε, 2δ)" holds only for ε ≤ 27.7 per release at δ = 1e-5 (18.2 at 1e-3) via CKS Cor 13. Every ε used (0.25, 1, 4) is below this, but the implication is not general; the paper now says so (`\RHdEpsstarFive`). New test.
3. **Citation numbering.** The paper cited "Thm. 14 / Cor. 13" (arXiv numbering) while its bib entry is the JPC 2022 article, where these are Thm 2.13 / Cor 2.12. This is now fixed, and the bib note records the mapping. The bib title was missing "The". `check_paper.py` now skips citation locators when it scans for decimals.
4. The G-H1 count "151 of 336" was not reproducible (no grid was recorded). A recount on a stated grid gives 146 of 336. At the benchmark's own parameters, the sum-release variance had been low by a relative 2.6e-16 / 3.0e-17 / 1.3e-16 (Adult / Credit-Card / Housing).
5. `integer_query` relied on its caller for the stratum-range check; it now checks itself.

**New findings, documented:**
- The ledger's float charge 3/(4c²) dominates the hardened path's exact ρ. This was verified in rationals for ε 0.05–16, δ 1e-9–1e-3, d ≤ 500 and groups of 2–3 records.
- The ledger admits a request at a relative tolerance of 1e-12 over budget, and the (ε, δ) conversions use root-finding tolerances of ~1e-10. Both are negligible but are not "exact".
- The timing caveat now cites the demonstrated timing attack on discrete samplers (Jin, McMurtry, Rubinstein & Ohrimenko, IEEE S&P 2022; verified via Crossref and arXiv).
- Data-dependent exceptions for out-of-domain records stay documented (G-H5, reviewer question 14).

**Tests:** 88 → 157 (all pass). 69 tests are in `tests/test_discrete_path_audit.py`; 11 of them were added today:
- the ledger charge is ≥ the exact ρ, checked in rationals;
- the range of the Prop. 1 implication;
- random adjacent pairs over random d, non-dyadic B and 8–24-bit grids, with Cauchy rows and NaNs;
- discrete Laplace and Bernoulli(exp(−γ)) against their exact laws;
- the `integer_query` stratum check.

**Benchmark rerun on the hardened path.** The full config was rerun with `--sampler discrete` (2,260 rows, 35 min, 4 threads, public seeds). The output is in `results/raw_discrete/`; the paper's Appendix C and Table 11 report it.
- **Untouched methods:** 1,622 of 1,720 rows are identical to the float run.
  - Linear: 580/580.
  - Forest: 370/420. The 50 others differ only in Housing loss-MIA AUC, by ≤ 4e-6.
  - MLP: 672/720. The 48 others are exactly the two MLP cells that were re-executed in isolation for the float run (Adult s0, Credit-Card s2). Drift there reaches 0.82 pp and 0.061 AUC.
- **Affected methods (108 cells):** the CI excludes zero in 3 cells for utility and 8 for LiRA AUC, against about 5 expected by chance.
- **CMR+retrain (36 cells):** max |Δutility| 0.23 pp, with 0 significant cells; max |ΔLiRA| 0.016, with 3 significant. Mean signed differences are +0.00 pp and −0.0002. The per-seed SD of Δutility is 0.14 pp, against 0.12 pp for the stream-only no-DP rows. So the sampler switch cannot be distinguished from re-drawing the post-processing randomness.
- **Gates:** 4 cell-gates now pass that failed with the float sampler, and 2 fail that passed. The CMR+retrain utility gate went forest 12→11 and MLP 11→12. The cohort comparison is unchanged (0/9 better, 0/9 worse). Median CMR+retrain wall time is 1.17 s, against 1.15 s with the float sampler.
- The ideal-sampler caveat is dropped only for these Appendix C numbers. The main tables still use the float run.

**Before/after numbers:**
- Main tables: unchanged (`results/raw/main.csv` untouched).
- `numbers.tex`: 4,750 → 4,938 macros. 188 are new; 3 changed, all from the sampler-comparison CSV, which was regenerated with the certified variances:
  - `\RDsUtilmaxabs` 0.04 → 0.06 pp (still 0 of 6 cells significant);
  - `\RDsRelmsdiscrete` 3.1 → 3.5 ms;
  - `\RDsRelmsmax` 15.1 → 30.3 ms (wall-clock on a shared box).

**Checks:**
- `check_paper.py` passes.
- The paper recompiles (24 pages, was 22).
- The review-packet PDF was rebuilt (17 pages).

**What remains:**
- Exact (ε, δ) for the hardened path via CKS Thm 15 / JPC Thm 2.14, which would remove the ε ≤ 27.7 restriction.
- A fixed-time sampler with a δ′ term, if timing adversaries come into scope.
- Ledger locking and tamper evidence.
- The main tables still come from the float sampler; switching them to the discrete run is a presentation decision for Parth.
- Then priorities 3–6 (stronger attacks, cohort-type experiments, TOFU/MUSE, independent reproduction).

---

## 2026-12-19 — Stronger verification attacks: 64-shadow online LiRA & before/after difference attacks (v0.2.4)

**Why:** Priority 1 from Parth's 15 Dec roadmap. The main grid's 8-shadow offline LiRA is weaker than online LiRA with many shadows (Carlini et al., 2022) and does not test an adversary who queries the model both before and after unlearning (Chen et al., CCS 2021).

**What changed:**
- Added `OnlineLiRA`, `balanced_inclusion` (exact $K/2$ IN and $K/2$ OUT shadows per target, SD floor $10^{-3}$), `attack_metrics` (AUC, TPR@1% FPR, TPR@0.1% FPR), and `difference_attack` (raw confidence drop and shadow-calibrated online-LiRA LLR drop) in `recallml/mia.py`.
- Added `experiments/strong_attacks.py` and ran the full 64-shadow (32 IN / 32 OUT) evaluation across all 3 datasets × 3 families × 4 forget sets × 5 seeds (1,360 runs) into `results/raw_attacks/attacks.csv`.
- Added `attack_outputs` in `experiments/analyze.py` emitting `results/summary/attacks_summary.csv`, `attacks_gates.csv`, `paper/generated/tab_attacks_gates.tex`, `tab_attacks_diff.tex`, and 288 new `\RAtk*` macros.
- Promoted 64-shadow online LiRA and before/after difference attacks to headline verification attacks in the paper (Abstract, Intro, Framework, Related Work, Setup, new Results §5.2 with Table `tab:attacks-gates`, Limitations, and Appendix D with Table `tab:attacks-diff`).
- Added 12 unit tests in `tests/test_strong_attacks.py` (suite: 157 → 169 passing), added spot checks for `results/raw_attacks/attacks.csv` in `experiments/check_paper.py`, wired `run_all.sh` (`SKIP_ATTACKS=1`), and re-verified `chen2021unlearning` in `paper/refcheck/verification.csv`.

**Before / after numbers:**
- **Reproduction vs `results/raw/main.csv`:** 1,335 / 1,360 rows match 8-shadow offline LiRA to $\le 10^{-9}$ (460/460 linear, 300/300 forest, 575/600 MLP; max $|\Delta\mathrm{AUC}| = 0.021$ from the 2 isolated MLP cells).
- **Original-model peak AUC (2% random):**
  - Random forest: 0.847 (8-shadow offline) → 0.906 (32-OUT offline) → **0.954** (64-shadow online; TPR@1% FPR up to **56.4%**).
  - MLP: 0.545 → 0.569 → **0.581** (TPR@1% FPR up to **4.1%**).
  - Linear: 0.521 → 0.527 → **0.520** (still near chance).
- **Full retrain under 64-shadow online LiRA:** 0 / 36 cells significantly above 0.5 (AUC 0.489–0.510).
- **LiRA-gap gate ($|\Delta\mathrm{LiRA}| + \mathrm{CI} \le 0.05$) across 236 cells (8-shadow offline → 32-OUT offline → 64-shadow online):**
  - Total: 170 → 158 → **165** / 236.
  - MLP retain fine-tune: 8 → 7 → **4 / 12** (exposed by online LiRA).
  - MLP CMR fast: 7 → 6 → **5 / 12**.
  - Forest retrain other-seed (noise floor): 10 → 8 → **12 / 12**; MLP noise floor: 9 → 6 → **11 / 12**.
  - **CMR + retrain:** forest 9 → 9 → **12 / 12**, MLP 9 → 9 → **9 / 12**, linear 10 → 9 → **10 / 12**.
- **Before/after difference attack (calibrated LLR drop, Chen et al. 2021):**
  - **Full retrain:** significantly above 0.5 in **17 / 36** cells (forest 11/12, AUC 0.536–0.824, TPR@1% FPR up to 23.2%; MLP 3/12, up to 0.561; linear 3/12, up to 0.539).
  - **CMR + retrain:** matches retrain rather than amplifying leakage (forest 11/12, AUC 0.545–0.821, TPR@1% FPR up to 21.5%; MLP 3/12, up to 0.574; linear 1/12, up to 0.534).
  - **Under-unlearning baselines (e.g. MLP SCRUB 1/12, fine-tune 3/12):** low difference-attack AUC occurs because the model barely moves on $F$, so difference attacks must be read jointly with post-unlearning online LiRA.
- `numbers.tex`: 4,938 → 5,226 macros (+288). Paper: 24 → 27 pages.

**Checks:** `pytest` (169/169 passing), `experiments/check_paper.py` (passing), `tectonic` PDF build clean.

**What remains (next priorities):**
- Priority 2: Cohort-type experiment (label-skewed, feature-skewed, geographically clustered, random cohorts, ≥10 seeds, CMR vs untilted copula vs retrain).
- Priority 3: LLM benchmarks on TOFU and MUSE (RTX-4050-compatible scope, checkpointed Colab T4 chunks for GPU parts).
- Priority 4: Independent-reproduction readiness (`REPRODUCE` guide + issue template).
- Priority 5: Production hardening of the ledger (locking, single-writer, tamper-evident log).

---

## 2026-12-22 — Controlled 20-seed cohort-type study and tilt-strength ablation (v0.2.5)

**Why:** Priority 2 (cohort-type experiments), run on 21–22 Dec with Parth's added requirements: a controlled design (full retrain, retain-only copula and RecallSynth-CMR on identical cohorts, seeds and retain-only encoder), four deletion patterns with geography only where real coordinates exist, 20 seeds, paired 95% CIs and effect sizes, per-dataset/per-model reporting, and a tilt-strength ablation. Goal: establish whether CMR's central cohort-utility contribution holds up.

**Locked protocol (fixed in `experiments/run_cohort_study.py` / `recallml/splits.py` before the first seed; locked in the repository, not externally registered):**
- Datasets × models: Adult, Credit-Card Fraud, California Housing × linear, random forest, MLP (hyperparameters as `configs/main.json`).
- Matched cohort size: 5% of the training pool (|F| = 750 Adult, 938 Credit-Card, 774 Housing) in every pattern and method.
- Patterns: random (all 3 datasets, control); label-skewed (all 3: Adult 80% y=1, Credit-Card up to 50% of pool frauds padded to |F|, Housing 80% top target quartile); feature-skewed (all 3: top 5% of `age`, `Amount`, `median_income`); geographically clustered (California Housing only, nearest 5% to a seed-hashed lat/lon anchor; no geographic features manufactured for Adult or Credit-Card). 10 dataset–pattern pairs × 3 families = 30 cells.
- Methods: `retrain`; retain-only Gaussian `copula` + retrain; `cmr` (ε=1.0, δ=1e-5) + retrain. Ablation: `cmr_tilt0` (DP stratum counts only, α=0), `cmr_tilt0.25`, `cmr_tilt0.5`, `cmr_tilt2.0`, and `cmr_nodp` (exact no-DP oracle aggregates, α=1).
- Hardened discrete-Gaussian sampler (public benchmark seeds, as in the rest of the benchmark).
- 20 seeds (0–19); 4,800 model fits (`results/raw_cohort/cohort.csv`).
- Primary metric: overall test utility (accuracy × 100 binary, R² × 100 regression); subgroup utility on the affected test slice is secondary.
- Primary comparison: CMR − retain-only copula. Secondary: CMR − retrain and copula − retrain.
- Statistics: paired 95% t-intervals, 10,000-resample paired bootstrap CIs, paired Cohen's d_z, two-sided paired t-test and Wilcoxon signed-rank, Holm–Bonferroni across the 30 cells (plus a structured-pattern-only Holm over 21 cells), and 80%-power minimum detectable effect.

**What changed:** new `recallml/cohort_stats.py`, cohort selectors in `recallml/splits.py`, ablation knobs `tilt_strength` and `use_forget_counts` in `recallml/synth.py` (defaults reproduce Algorithm 1 exactly), `experiments/run_cohort_study.py`, `experiments/cohort_analysis.py` (hooked into `analyze.py`), `run_all.sh` step for the cohort study (`SKIP_COHORT=1`), `tests/test_cohort_study.py` (suite 169 → 177), spot checks in `check_paper.py`, paper Appendix E with two figures and two tables, and text in Abstract, Results and Limitations.

**Primary result — CMR vs retain-only copula (Holm p < 0.05 over 30 cells):** CMR significantly better in **3/30** cells, all linear; significantly worse in **3/30**; 0 significant wins on forests or MLPs; 0/3 geographically clustered Housing cells significant. Mean Δ across 30 cells **−0.10 pp**; median MDE₈₀ 0.10 pp.
- Wins: Credit-Card feature-skewed linear +0.144 ± 0.056 pp (d_z +1.20, Holm 0.001); Housing label-skewed linear +0.100 ± 0.033 pp (d_z +1.44, Holm <0.001); Credit-Card label-skewed linear +0.025 ± 0.012 pp (d_z +1.01, Holm 0.006).
- Losses: Housing feature-skewed linear −0.755 ± 0.065 pp (d_z −5.47, Holm <0.001); Adult random MLP −0.284 ± 0.136 pp (d_z −0.98, Holm 0.008); Housing random linear −0.068 ± 0.029 pp (d_z −1.08, Holm 0.003).
- By dataset (mean Δ; wins/losses): Adult −0.02 pp (0/1 of 9); Credit-Card +0.02 pp (2/0 of 9); Housing −0.25 pp (1/2 of 12). By family: linear −0.04 (3/2 of 10), forest +0.03 (0/0 of 10), MLP −0.29 (0/1 of 10).
- Housing feature-skewed MLP −2.198 ± 1.691 pp (d_z −0.61) is large but not Holm-significant (0.326).

**Secondary — vs full retrain (Holm over 30 cells):** CMR wins 2, loses 6 (wins: Credit-Card feature-skewed linear +0.104 pp, Credit-Card label-skewed linear +0.031 pp; losses all on Housing: feature-skewed forest −0.356, feature-skewed linear −0.938, geo forest −0.244, label-skewed forest −0.334, random forest −0.329, random linear −0.165). Retain-only copula wins 0, loses 8, all on Housing linear/forest (−0.08 to −0.39 pp). So on California Housing, synthetic replacement itself (with or without CMR) costs utility relative to retraining on the retain set alone.

**Tilt-strength ablation (Δ vs copula, pp):**
- Label-skewed linear gains are already present at α=0 (DP stratum-count allocation only): Housing +0.114 at α=0 vs +0.100 at α=1; Adult +0.082 vs +0.088; Credit-Card +0.023 vs +0.025. Subgroup utility on the depleted stratum rises in all 9 label-skewed cells.
- Feature-skewed Housing degrades monotonically with α: linear −0.210 (α=0) → −0.518 → −0.657 → −0.755 (α=1) → −0.730 (α=2); MLP +0.013 → −1.095 → −2.048 → −2.198 → −2.211. The no-DP oracle is almost identical (−0.728 linear, −2.107 MLP), so this is the exponential tilt itself, not DP noise: tilting a retain-only generator toward a deleted feature tail is out of support and collapses effective sample size (subgroup R² × 100: linear −25.5, MLP −79.8).
- Random cohorts: small DP-tilt tax that vanishes without DP noise (Adult MLP −0.284 at α=1 vs −0.049 no-DP and +0.007 at α=0; Housing linear −0.068 vs −0.001 no-DP and +0.002 at α=0).
- Caveat: Credit-Card feature-skewed linear is +0.144 under DP CMR but −0.088 with the no-DP oracle, so that win cannot be attributed cleanly to accurate contribution matching.

**Honest diagnosis:** The 20-seed study does not establish a broad CMR cohort-utility advantage. CMR helps in a narrow setting (linear models on label- or feature-skewed classification cohorts, ≤0.15 pp), and the label-skewed part of that comes mostly from DP stratum-count allocation rather than the exponential feature tilt. On feature-skewed regression the tilt actively hurts, and the tilt introduces a small DP-noise cost on unshifted random cohorts. The primary metric and cohort definitions were not changed after seeing results.

**Checks:** `pytest` 177/177 passing; `experiments/check_paper.py` passing (230 macros used, 0 missing; 16 re-derived from raw CSVs OK); PDF rebuilt with tectonic, 27 → 29 pages. Fixed during verification: four ablation macros in `results.tex` were spelled `Cmrtiltzero` but generated as `CmrtiltZero`; "pre-registered" wording changed to "protocol-locked" because the protocol was locked in code but never registered externally. Three regenerated older figure PDFs differed only in creation timestamps and were restored.

**What remains (next priorities, per Parth's 21 Dec order):**
- Independent reproduction readiness (REPRODUCE guide + issue template).
- TOFU and MUSE LLM benchmarks (Colab T4, chunked/checkpointed); LLM claims kept separate until evaluated.
- Privacy ledger hardening (locking, single writer, concurrency tests, tamper-evident log).

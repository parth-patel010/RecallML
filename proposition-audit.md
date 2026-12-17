# Line-by-line audit of Proposition 1 (RecallSynth-CMR)

*Audit date: 9 Dec 2026 (IST). Code audited: `a0e39a1` plus the two small fixes below. Paper: `paper/sections/method.tex` (Proposition 1), Appendix "Audit of Proposition 1".*

**Verdict.** Proposition 1 — CMR+retrain is (2ε, 2δ)-DP per request, conditional on R and |F|, under replace-one adjacency — **holds as a statement about the mathematical mechanism**, with the stated sensitivities (count √2, sum 2B) and noise scales, once two domain gaps in the code are closed (fixed today, no effect on any benchmark number) and three implicit assumptions are made explicit (secret randomness, exact arithmetic, label domain). A joint analysis of both releases as one Gaussian mechanism gives a tighter bound, (0.94, 1e-5) at ε = 1 per release, which the paper now reports as a remark; the headline stays (2ε, 2δ). The byte-identical preprocessing tests are **regression tests of the proof's premises, not a proof of DP.**

## 1. The mechanism as implemented

`recallml/synth.py`:

| Step | Code | Reads F? |
|---|---|---|
| Retain-only artefacts: encoder φ_R (levels, mean, sd), target mean/sd (regression), strata edges (regression quartiles of y_R), per-stratum copulas, B = 95th pct of ‖φ_R(r)‖₂ over r ∈ R | `CMRArtifacts.__init__` | No (takes only `frame_R, y_R`) |
| Strata of F: binary → label; regression → `searchsorted(edges_R, y)` | `strata(y_F, task, cop.edges)` in `cmr_replacement` | Yes (query input) |
| Feature map: φ_R(x) (one-hot + standardised numerics), plus standardised target for regression | `CMRArtifacts.phi` → `phi_matrix` | Yes (query input) |
| Clip: per-record L2 on the whole vector; non-finite row → 0 (**new**) | `clip_rows` | Yes (query input) |
| Query q(F) = (n, Σ): n_s = #records in stratum s; Σ_s = Σ clip_B φ_R(x) | `forget_aggregates` | Yes |
| Noise: n + N(0, σ_c² I), σ_c = √2·c; Σ + N(0, σ_Σ² I), σ_Σ = 2B·c; c = √(2 ln(1.25/δ))/ε | `forget_aggregates`, `gaussian_sigma` | — |
| `del PhiF, stF`; everything below uses only (ñ, Σ̃), artefacts, n_f, rng | `cmr_replacement` | No |
| Allocation: clamp max(ñ,0), uniform fallback if all ≤ 0, largest remainder to public n_f | `allocate` | No |
| Per stratum with k_s > 0 and a retain copula: pool, shrunk target, tilt, sample | `cmr_replacement`, `tilt_weights` | No |
| CMR+retrain: θ = A(φ_R(R ∪ S)), fixed model seed | `experiments/run_experiments.py` | No |

## 2. Sensitivity (re-derived)

Adjacency: F, F' with |F| = |F'| (public), R fixed, differing in one record x ↦ x'. Let a = stratum(x), b = stratum(x'), u = clip_B φ_R(x), u' = clip_B φ_R(x'), so ‖u‖, ‖u'‖ ≤ B.

* **Strata are per-record functions.** Binary: the label. Regression: `searchsorted(edges_R, y)`; edges come from R only (checked: `test_cmr_strata_use_retain_only_edges` asserts the edges object passed is `art.copula.edges`; `test_cmr_artifacts_byte_identical_under_replace_one` checks the edges do not move). So a, b depend on x, x' only.
* **Case a = b.** Δn = 0. ΔΣ_a = u' − u, ‖·‖ ≤ 2B. Other rows unchanged. ⇒ ‖Δn‖ = 0, ‖ΔΣ‖_F ≤ 2B.
* **Case a ≠ b (cross-stratum).** Δn = e_b − e_a ⇒ ‖Δn‖ = √2 exactly. ΔΣ_a = −u, ΔΣ_b = +u' ⇒ ‖ΔΣ‖_F = √(‖u‖² + ‖u'‖²) ≤ √2·B.
* **Per-release sensitivities:** Δ_n = max(0, √2) = √2; Δ_Σ = max(2B, √2B) = 2B. **These match the code** (`gaussian_sigma(np.sqrt(2), …)`, `gaussian_sigma(2 * B, …)`; checked by `test_noise_scales_use_stated_sensitivity_and_shapes_are_data_independent`).
* **Norm used.** The sum release is a K×d matrix; the Gaussian mechanism adds i.i.d. noise per entry, so the relevant norm is the Frobenius (= ℓ2 of the flattened vector) norm. That is what the proof uses.
* **Clip.** Per-record ℓ2 clip of the *whole* φ vector (not per coordinate). For regression the standardised target is a coordinate of φ and is clipped with it; for binary tasks the label is not in φ and enters only through the stratum (`test_clip_is_per_record_l2_and_includes_regression_target`).
* **Tightness.** 2B is attained for a same-stratum swap of two antipodal clipped rows (`test_sum_bound_is_attained_up_to_constant`). Whether antipodal rows exist depends on φ_R's geometry (one-hot coordinates are ≥ 0), so 2B is an upper bound that may be loose by a constant on real data.
* **Property test.** `test_sensitivity_bound_on_random_adjacent_pairs` (binary and regression): 400 random adjacent pairs each, with |F| ∈ [1, 59], replacement records drawn as pool records, extreme outliers (up to 1e5 standard deviations, unseen category, target up to ~1e4), forced cross-stratum moves, and NaN features. It asserts ‖Δn‖ ≤ √2, ‖ΔΣ‖_F ≤ 2B, the whitened joint difference ≤ √(3/2)/c, and that each case (cross, same, clipped, NaN) is exercised ≥ 20 times.
* **Release dimension is data-independent.** K (2 or 4) and d come from R; the noise shapes are the same for different F (asserted in the noise-scale test).

### 2.1 Gaps found in the sensitivity step and how they were closed

| # | Gap | Effect | Fix |
|---|---|---|---|
| G1 | A record with a non-finite feature (NaN/inf) made `clip_rows` return NaN (NaN·min(1, B/NaN)), so Σ became NaN: the per-record norm bound — and hence Δ_Σ — failed for such inputs. | Domain gap (the benchmark data is all finite). | `clip_rows` maps any row with a non-finite entry to the zero vector (a per-record deterministic rule; the bound now holds for every input). |
| G2 | For binary tasks a label outside {0,1} gives a stratum ≥ 2; `np.bincount(minlength=2)` then silently grows the count vector, changing the release dimension (and crashing later). | Domain gap (labels are 0/1 in the benchmark). | `forget_aggregates` raises `ValueError` *before drawing any noise* if a stratum index is outside {0..K−1}. The universe of records in Proposition 1 is now stated: binary label ∈ {0,1}. |

Both fixes leave the CMR output **byte-identical** on all three benchmark datasets (checked by running old and new `cmr_replacement` on Adult, Housing and Credit-Card with ε = 1 and with exact aggregates; identical hashes). No experiment needed rerunning and no benchmark number moved.

Remaining arithmetic caveat (not fixed): in floating point, `clip_rows` gives norms ≤ B(1 + O(ulp)), and float summation of n_f rows can change by more than 2B under replace-one (Casacuberta et al., CCS 2022, show this for bounded sums under exactly this "bounded DP" adjacency). The proposition is stated in exact arithmetic.

## 3. Each release: Gaussian calibration and exact δ

* Classic calibration σ = Δ·√(2 ln(1.25/δ))/ε (Dwork & Roth 2014, Thm A.1) is proved only for ε < 1. The main setting uses ε = 1 and the ablation ε = 4, so the paper instead checks the exact privacy profile (Balle & Wang 2018, Theorem 8, verified in the PMLR PDF): N(0, σ²I) on an ℓ2-sensitivity-Δ query is (ε, δ)-DP **iff** δ ≥ Φ(Δ/(2σ) − εσ/Δ) − e^ε Φ(−Δ/(2σ) − εσ/Δ). The profile depends only on Δ/σ = 1/c, so it is the same for both releases.
* Independent numerical verification (`review-packet/verify_delta.py`): (a) closed form in mpmath at 50 digits, (b) direct numerical integration of the privacy-loss random variable, δ(ε) = E[(1 − e^{ε−L})₊], L ~ N(μ²/2, μ²) — a derivation that does not use the closed form, (c) Google's `dp_accounting` PLD accountant (v0.7.0, `GaussianDpEvent`, discretisation 1e-5).

| ε per release | c | Δ/σ | δ (ours, scipy) | δ (mpmath closed form) | δ (integral) | δ (dp_accounting PLD) | Paper |
|---|---|---|---|---|---|---|---|
| 0.25 | 19.379 | 0.0516 | 7.101e-9 | 7.101244e-9 | 7.101244e-9 | 7.101244e-9 | 7.1×10⁻⁹ ✓ |
| 1 | 4.845 | 0.2064 | 4.114e-8 | 4.113692e-8 | 4.113692e-8 | 4.113692e-8 | 4.1×10⁻⁸ ✓ |
| 4 | 1.211 | 0.8256 | 6.845e-7 | 6.844938e-7 | 6.844938e-7 | 6.844938e-7 | 6.8×10⁻⁷ ✓ |

All three routes agree to ≥ 7 significant digits, and every value is below δ = 1e-5. So each release is (ε, δ)-DP at every ε used. The comparison against mpmath (both routes) is now a test (`test_exact_delta_matches_independent_implementations`).

## 4. Composition

* **Basic composition** (Dwork & Roth 2014, Thm 3.16): two (ε, δ)-DP mechanisms on the same data, run with independent noise, give (2ε, 2δ). The two noise vectors are independent draws (`rng.normal` twice). The second release does not depend on the first's output, so even adaptivity is not needed. ✓ The stated bound holds.
* **Tighter joint analysis.** The pair is one Gaussian mechanism q(F) + N(0, diag(σ_c² I, σ_Σ² I)). Whitening by W = diag(σ_c⁻¹ I, σ_Σ⁻¹ I) is an invertible map applied to the output, so it does not change the privacy profile, and Wq + N(0, I) is a Gaussian mechanism whose ℓ2 sensitivity is the worst whitened difference:
  * same stratum: √(0 + (2B/σ_Σ)²) = 1/c;
  * cross stratum: √((√2/σ_c)² + (√2 B/σ_Σ)²) = √(1/c² + 1/(2c²)) = √(3/2)/c.
  So μ_joint = √(3/2)/c, **independent of B**. (For comparison, composing two Gaussians of 1/c each gives √2/c, i.e. μ-GDP composition, still tighter than basic composition.) The joint mechanism's exact profile then gives, with δ = 1e-5:

| ε per release | μ_joint | ε_joint at δ = 1e-5 | exact δ_joint at 2ε | stated (basic) |
|---|---|---|---|---|
| 0.25 | 0.063 | 0.21 | 1.3e-17 | (0.5, 2e-5) |
| 1 | 0.253 | 0.94 | 1.1e-16 | (2, 2e-5) |
| 4 | 1.011 | 4.43 | 7.6e-15 | (8, 2e-5) |

  (`cmr_joint_mu`, `cmr_joint_delta`, `cmr_joint_epsilon` in `synth.py`; paper macros `\RDpjoint*` generated by `experiments/analyze.py`; checked against mpmath in `test_joint_accounting`. dp_accounting PLD gives δ_joint(2ε) ≤ 5.6e-16 at ε = 1, consistent with its pessimistic discretisation.) The joint ε at ε = 1 per release is below 1 because the classic calibration is conservative. The paper keeps (2ε, 2δ) as the headline (simpler, and it is what the code's docstrings and the earlier text promised) and reports the joint numbers as a remark.

## 5. Post-processing

Everything after `del PhiF, stF` is a function of (ñ, Σ̃), the retain-only artefacts, public n_f, public hyperparameters (pool_factor, γ, ε, δ, B) and the rng. Data-dependent choices checked:

* `max(ñ, 0)` clamping, the all-non-positive → uniform fallback, and the largest-remainder allocation: functions of ñ and n_f. ✓
* Strata with no retain copula (`s not in cop.per`, < 5 retain rows) are skipped: depends on R only. Side effect: |S| can be < |F| in that edge case; privacy unaffected, the output size is then not exactly |F|. (Not triggered in the benchmark; noted.)
* Shrinkage κ = σ_Σ/B = 2c: public. ✓
* Tilt, pool sampling, `rng.choice` without replacement: functions of the above plus rng. ✓
* Training A with a fixed seed on φ_R(R ∪ S): ✓ (CMR+retrain only).
* `test_cmr_output_depends_on_F_only_through_dp_aggregates` replaces the releases by a constant and checks the output is byte-identical for F and F' (regression test of this step).

## 6. Randomness

* The proof needs the noise (and post-processing randomness) to be independent of F **and unknown to the adversary**. The earlier statement only said "seeds chosen independently of the contents of F", which is necessary but not sufficient. **Weakened/clarified in the paper:** the proposition now requires secret randomness, and the paper says that the benchmark's seeds are fixed and public for reproducibility, so the benchmark runs *evaluate* the mechanism and are not themselves private releases.
* In `run_experiments.py`, the rng for each (family, forget-config) cell is `default_rng([seed, config, 2026])`; before the main `cmr` variant it is consumed only by the RS-Random and RS-Copula samples, whose draw counts depend on n_f and R. So the main variant's randomness is a function of public quantities, independent of F's contents. ✓
* The ablation variants (`cmr_nodp`, `cmr_eps0.25`, `cmr_eps4`) run after `cmr` on the same stream; the number of draws in `cmr`'s post-processing depends on its noisy counts, so each later variant's randomness depends on an earlier release. As a set they are not independent releases. Each would be deployed alone, so the per-variant guarantee is unaffected. Documented, not changed (changing it would alter ablation outputs).
* Ideal sampler: numpy's floating-point Gaussian is not a hardened DP sampler (Mironov 2012). Kept as a caveat.

## 7. What reads F outside `forget_aggregates`

* In `cmr_replacement`: `strata(y_F)` and `art.phi(frame_F, y_F)` compute the query input that `forget_aggregates` consumes. Nothing else.
* In the experiment harness: evaluation (MIA, utility on F, `privacy_report`) reads F, but those are measurements, not part of θ. RS-Copula/RS-Random also skip F entirely. CMR fast (fine-tune / warm-start from the original model) and the gradient-matching ablation do depend on F outside the releases: **not covered**, as the paper says.
* Wall-clock time is recorded per method. It is a function of the release and R (post-processing) except for the aggregation itself, whose time depends on |F|; timing side channels are outside the model.

## 8. Scope

* **Per request.** One deletion request, one pair of releases. Repeated requests touching the same people compose; that analysis (including what "lifetime" budget to state) is the next audit item, not done.
  *Update 15 Dec 2026:* addressed. Proposition 1 stays per request; a per-individual lifetime zCDP guarantee under a budget ledger is stated in review-packet/statement.md (Corollary L) and the paper (Corollary 1). A hardened discrete-Gaussian release path is also available. See IMPROVEMENT_LOG.md (15 Dec).
* **Conditioning.** R, |F|, and which records are in F are public; the guarantee protects the *contents* of each record of F. Add/remove adjacency (|F| secret) is **not** claimed; it would change the count sensitivity to 1 and the sum sensitivity to B but would make allocation use a noisy total.
* **Covers CMR+retrain only**, not CMR fast and not the other unlearning methods.
* **Does not mean F's influence is removed.** Aggregate information about F is retained by design.
* **Not a proof of correctness of the code.** The tests are property/regression tests on random and adversarial cases; they can find counterexamples but cannot prove absence.

## 9. Changes made today

* Code: `clip_rows` (non-finite → 0), `forget_aggregates` (domain check), new `cmr_joint_mu`, `cmr_joint_delta`, `cmr_joint_epsilon`; `experiments/analyze.py` emits `\RDpjoint{mu,eps,delta}Eps*` macros.
* Tests: `tests/test_prop1_sensitivity.py` (14 tests; suite 40 → 54).
* Paper: Proposition 1 restated (one request; secret randomness; label domain; non-finite features allowed), proof step (i) rewritten for the joint vector with the clipping definition, joint-accounting remark, regression-test disclaimer, floating-point summation caveat (Casacuberta et al. 2022, verified via Crossref DOI 10.1145/3548606.3560708), new Appendix "Audit of Proposition 1", limitations updated.
* External-review packet: `review-packet/`.

---

# 10. End-to-end audit of the hardened path (`sampler="discrete"`), 15–16 Dec 2026 (IST)

*Code audited: `c1c19c4` (v0.2.2). Started 15 Dec (run cut off before commit), reviewed and completed 16 Dec. Fixes below are in v0.2.3. Question: does the discrete Gaussian's guarantee hold for the whole hardened path, from raw forget records to the released aggregates and the tilted replacement data, and not only inside the noise sampler?*

**Verdict.** Yes, with the fixes below. The released pair (noisy integer counts, noisy integer sums) is ρ = 3/(4c²)-zCDP per request under replace-one adjacency with |F| public (Canonne, Kamath & Steinke, arXiv:2004.00010v6, **Theorem 14**, multivariate discrete Gaussian with independent coordinates and a weighted ℓ2 sensitivity; conversion to (ε, δ) by **Corollary 13**; numbering checked against the arXiv v6 PDF; in the JPC 2022 version, which the paper's bibliography cites, these are **Theorem 2.13** and **Corollary 2.12**, and the paper now uses the JPC numbers — see 10.7). This is the ρ the ledger charges (the float charge dominates the exact ρ under the certified variances; checked in rationals, 10.7), and it implies Proposition 1's (2ε, 2δ) at every ε used — **but not for every ε** (only ε ≤ 27.7 per release at δ = 1e-5; 10.7). Before the fixes the guarantee was carried through for every input and parameter the benchmark uses, but **three statements in the code/docs were stronger than what the code did**: the variance was not *certified* to be at least the calibrated variance (off by ~1e-16 relative, negligible but the claim was false), the "exact integer" norm check could be bypassed by extreme *public* parameters (int64 overflow), and the timing caveat was incomplete. All are fixed in code or weakened in text. Two minor input-handling issues (data-dependent floating-point warnings; binary labels truncated instead of rejected) are fixed on the hardened path.

## 10.1 The path, step by step

| # | Step | Code | Finding |
|---|---|---|---|
| 1 | Size check: \|frame_F\| = \|y_F\| = public n_f | `cmr_replacement` (**new**) | Previously not checked; a caller passing n_f ≠ \|F\| would have broken the "\|F\| public" premise (allocation uses n_f, counts use the real F). Now raises before anything else. |
| 2 | Binary labels exactly in {0,1} | `cmr_replacement`, discrete path (**new**) | `astype(int)` truncated 0.7 → 0, −0.5 → 0, 1.9 → 1, so G-M2's "negative labels are rejected" was inaccurate for labels in (−1, 0). The hardened path now rejects any label ≠ 0/1 before any noise (test with 0.7, −0.5, 1.9, NaN, 2). The float path is unchanged (benchmark comparability; documented). |
| 3 | Strata | `strata` (retain-only edges) | Per-record function. Regression: NaN target → top stratum via `searchsorted` (in range), and its φ row is non-finite → zero vector (test). Out-of-range strata rejected before noise (9 Dec fix). |
| 4 | Feature map φ_R | `CMRArtifacts.phi` | Per-record function of retain-only artefacts. Unseen category → all-zero one-hot block. A non-numeric value in a numeric column makes the encoder raise (see 10.4). |
| 5 | NaN/inf, clip to B | `_clip_rows_safe` (**new**, hardened path only) | Old `clip_rows` computed ‖x‖ with squares, so entries ≳ 1e154 overflowed: the row was mapped to 0 (privacy-neutral) **and numpy printed a RuntimeWarning — a data-dependent side output.** New clip scales each row by its max-abs entry first (no overflow/underflow), returns rows inside the ball unchanged, and runs under `np.errstate(all="ignore")`; the whole F-reading block of `cmr_replacement` also runs under `errstate`. Test: adversarial rows with warnings-as-errors. |
| 6 | Round to grid γ = B/2^16 | `integer_rows`, `np.rint` | Round half to even, symmetric for negatives; error ≤ 1/2 per coordinate, incl. exact ties (tested with Fractions on rows (k ± ½)γ). Deterministic per record, so the map record → v is a fixed function and adjacency is preserved. |
| 7 | Exact integer norm check ‖v‖² ≤ M², M = ⌊2^16 + √d/2⌋ + 1 | `integer_rows` | This is what makes the bound independent of float error analysis. **Bug (public parameters only):** with B so small that γ underflows to 0 (e.g. B = 5e-324), U/γ = ±inf, the int64 cast gives −2^63, and `V*V` **wraps to 0**, so the check passed rows with unbounded entries; with `grid_bits` ≥ ~31 the squared norm overflowed int64 too (verified on `c1c19c4`: a row (1,1,1) at 40 bits gave sq = 1.5e12 instead of 1.2e24). Neither affects the benchmark (B ≈ 2–5, 16 bits), and neither depends on F's contents, but the "exact integer" claim was false for those parameters. **Fix:** 1 ≤ grid_bits ≤ 24, γ must be a normal float, d·(2^b + 2)² < 2^62 and \|F\|·(2^b + 1) < 2^62 (else `ValueError` before noise), plus a defensive clamp to ±(2^b + 1). The check never fires on real data: ‖v‖ ≤ ‖u‖/γ + √d/2 ≤ 2^16(1 + O(d·ulp)) + √d/2 < M, and the margin M − (2^16 + √d/2) exceeds the float error by orders of magnitude for every d ≤ 5000 (test). |
| 8 | Integer sums | `integer_query` (**new**) | int64 counts (`bincount`) and sums (`np.add.at`, fixed-shape scatter-add, replacing per-stratum boolean masks whose cost depended on stratum sizes). No float re-entry; exact equality with a Python-int recomputation tested; shape (K, d) independent of F (tested for \|F\| = 0, 1, 37, all in one stratum). |
| 9 | Sensitivity in grid units | — | Same stratum: Δn = 0, ‖ΔS‖_F ≤ 2M. Cross: ‖Δn‖² = 2, ‖ΔS‖²_F ≤ 2M². Checked exactly (Python ints) on 900 adjacent pairs including ties, rows at norm exactly B, ±1e308, 1e154, 5e-324, ±inf, NaN; each case exercised ≥ 10 times. The 2M bound is attained in grid units by antipodal rows ±B·e₁ ((2·2^16)² ≤ 4M²). |
| 10 | Variance calibration | `discrete_variances` → `dgauss.calibrated_variance` (**new**) | **Bug (claim false, effect negligible):** the old code rounded up the *float* (2Mc)² to a rational. For variances above ~2^22 the float itself can be below the real (2Mc)² by more than the 2^-30 slack: in 151 of 336 (ε, δ, d, release) combinations tested against 60-digit mpmath the sampled variance was below the calibrated one (relative shortfall ≲ 1e-15, so ρ was larger than stated by a relative ~1e-15). **Fix:** exact rational computation, with ln(1.25/δ) inflated by a relative margin 2^-40 (≫ its float error) and the result rounded up to 2^-30. Tested ≥ the 60-digit value in all 280 combinations and within 1e-11 relative of it. |
| 11 | zCDP and (ε, δ) | `accounting.cmr_request_rho`, `zcdp_epsilon_cks` | With σ_c² ≥ 2c² and σ_S² ≥ 4M²c²: Σ_j Δ_j²/σ_j² ≤ 2/(2c²) + 2M²/(4M²c²) = 3/(2c²) (cross) and ≤ 1/c² (same stratum). CKS Thm 14 ⇒ ρ = 3/(4c²) = μ²/2, the ledger's charge (tested exactly with Fractions on the adversarial pairs, and ρ vs mpmath). Conversion: CKS Cor 13 (`zcdp_delta_cks`, already checked against mpmath); Proposition 1's (2ε, 2δ) is implied (test). The exact GDP curve is **not** used for this path (it holds for the continuous Gaussian only). |
| 12 | Sampler | `dgauss.py` | Line-by-line equal to CKS Algorithms 1–3 (Bernoulli(exp(−γ)) by von Neumann's series and the ⌊γ⌋ split; discrete Laplace with integer t; t = ⌊σ⌋ + 1 computed exactly as isqrt(⌊σ²⌋) + 1; acceptance exp(−(\|y\| − σ²/t)²/(2σ²))). Only `rng.randrange(n)` is used (exact uniform integers; a stub with no float method passes); default source `secrets.SystemRandom` (the same choice as CKS's reference implementation). |
| 13 | Noise added, then floats | `_forget_aggregates_discrete` | Floats re-enter only after noise: `counts.astype(float)`, `sums.astype(float) * γ` (post-processing; values ≪ 2^53 so the casts are exact). Tested by mocking the sampler (variances passed are `Fraction`s equal to the certified ones). |
| 14 | Everything after the release | `cmr_replacement` | Unchanged from §5: functions of the releases, retain-only artefacts, n_f and the numpy stream. On the discrete path the noise comes from `dg_rng` (separate from the post-processing stream), which answers reviewer question 4 for this path. |
| 15 | Ledger | `accounted_cmr_replacement` | Charges (and persists atomically to disk) before the first draw: tested on the discrete path by a spy on the sampler that reloads the ledger file at the first call (alice charged ρ, bob with two records 4ρ). |

## 10.2 Statistical tests of the sampler (new, `tests/test_discrete_path_audit.py`)

* Goodness of fit against the exact discrete Gaussian pmf (normalised over ±40σ) for σ² ∈ {1/3, 9/4, 7/3, 201/4, 1000/7} and the count-release variance actually used (≈ 47 at ε = 1): χ² over every integer with expected count ≥ 20 plus pooled tails, two-sided binomial tests of P(\|X\| > 2σ) and P(\|X\| > 3σ), and the empirical variance against the *exact* discrete variance (which is < σ², CKS Cor 17). 20,000 draws each, fixed seeds, threshold p > 1e-3.
* Large variances (σ² = 10^8 + 1/3 and the sum-release variance ≈ 4.3e11 at ε = 1): KS test of X/σ against N(0, 1) and the 3σ tail mass.
* Full path: 6,000 releases of a fixed F through `forget_aggregates(sampler="discrete")`; the count residuals pass a χ² test against the pmf at the certified variance, and the sum residuals (in grid units) a KS test.
* Old tests kept (Bernoulli frequencies, discrete Laplace moments, one χ² at 9/4, moments at 1e8).

## 10.3 Timing (claim weakened)

The old text (G-T1, dgauss docstring) said the sampler's running time "depends on the noise draws but not on the query value". That is true but misleading. CKS (Sec. 5.4; footnote 13 in arXiv v6) note that the number of *rejected* rounds reveals only rejected candidates. The JPC version of the same section adds that Jin, McMurtry, Rubinstein & Ohrimenko (IEEE S&P 2022, doi:10.1109/SP46214.2022.9833672; verified 16 Dec via Crossref and arXiv:2112.05307) demonstrated a timing attack against CKS's reference implementation; their abstract states that an observer timing the noise draw can predict the noise magnitude, which is exactly the accepted-round effect described here. But the work in the *accepted* round grows with the accepted value: the geometric loop in `discrete_laplace` runs ⌊\|Y\|/t⌋ times, `bernoulli_exp` runs ⌊γ⌋ rounds with γ = (\|Y\| − σ²/t)²/(2σ²), and the Fractions grow with \|Y\|. An adversary who can time individual draws learns about \|noise\|, and with the released value, about the query. Timing adversaries remain outside the threat model; the text now says this precisely. The integer query itself now costs O(\|F\|·d) independent of the strata composition (`np.add.at`), but the rest of the pipeline (encoder, tilt, training) is not constant-time.

## 10.4 Data-dependent exceptions (documented, not changed)

The hardened path raises `ValueError` before any noise for: a binary label ≠ 0/1, a stratum out of range, mismatched sizes; the encoder raises for a non-numeric value in a numeric column. An exception reveals that F contains a record outside the stated universe, so the universe is defined to exclude such records and the operator must validate the schema of stored records (they were already in the training data). Under `accounted_cmr_replacement` the ledger has already been charged when such an exception is raised (conservative; never refunded). Whether to keep raising or map such records to a fixed default is reviewer question 6.

## 10.5 Benchmark rerun on the hardened path (done 16 Dec 2026)

`python3 experiments/run_experiments.py --sampler discrete --out results/raw_discrete` (same `configs/main.json`, 5 seeds, 2,260 rows, one process with 4 threads, 35 min wall-clock, 16 Dec 11:19–11:54 IST). The discrete noise comes from public `random.Random(dg_seed)` seeds, so this is a reproducible *evaluation* of the hardened mechanism, not a private release. Analysis: `experiments/analyze.py` → `results/summary/discrete_benchmark.csv`, `paper/generated/tab_discrete_bench.tex`, macros `\RDbm*` (paper Appendix C, Table 11).

* **Untouched methods** (never read the releases): 1,622 of 1,720 rows identical to the float run in every non-timing column. Linear 580/580. Forest 370/420: the 50 others differ only in Housing loss-MIA AUC by ≤ 4e-6 (float rounding). MLP 672/720: the 48 others are exactly the two MLP (dataset, seed) cells — Adult seed 0, Credit-Card seed 2 — that were re-executed in isolation and spliced into the float run (REPRODUCIBILITY.md); drift there up to 0.82 pp utility, 0.061 LiRA AUC.
* **Affected methods** (CMR+retrain, CMR fast, CMR fast ε = 0.25 / 4, and the stream-only no-DP and gradient-matched rows), 108 cells: the 95% CI of the per-seed difference (discrete − float) excludes zero in 3 cells for utility and 8 for LiRA AUC (≈ 5 expected by chance per metric).
* **CMR+retrain** (36 cells): max per-cell mean |Δutility| 0.23 pp (0 CIs exclude zero), max |ΔLiRA AUC| 0.016 (3 cells); mean signed Δ +0.00 pp and −0.0002; per-seed SD of Δutility 0.14 pp vs 0.12 pp for the no-DP rows, whose differences come only from the changed post-processing stream. So the sampler switch is indistinguishable from re-drawing the post-processing randomness.
* **Gates** (Table 11): 4 cell-gates pass that failed with the float sampler, 2 fail that passed. CMR+retrain utility gate: linear 12→12, forest 12→11, MLP 11→12; LiRA gate unchanged (10, 9, 9 of 12). Cohort: 0 of 9 cells significantly better or worse than retrain (unchanged).
* **Cost:** median CMR+retrain wall time 1.17 s (discrete) vs 1.15 s (float).
* The ideal-sampler caveat is dropped only for these rerun numbers; the main tables still come from the float run.

## 10.6 What remains

* Constant-time or time-padded sampling (e.g. a fixed-time budget with a δ′ failure term, CKS Sec. 5) if timing adversaries are in scope.
* The float path (benchmark default, main tables) still assumes an ideal sampler and exact arithmetic; only the rerun in 10.5 / paper Appendix C comes from the hardened path.
* Exact (ε, δ) for the hardened path via CKS Thm 15 (JPC Thm 2.14) instead of the zCDP conversion, which would remove the ε ≤ 27.7 restriction in 10.7(1).
* Ledger locking / tamper evidence (unchanged).
* Data-dependent exceptions (10.4): reviewer question 6.
* These are property and statistical tests; they search for counterexamples and do not prove DP.

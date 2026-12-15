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

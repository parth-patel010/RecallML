# Proof of Proposition 1 (step-numbered)

Notation as in `statement.md`. Fix R (hence all retain-only artefacts A_R, K, d, B, c) and n_f. Let F ≃ F': F' is F with one record z = (x, y) replaced by z' = (x', y').

## Part I — Sensitivity

**Step 1 (per-record boundedness).** For every record, u := clip_B φ_R(z) satisfies ‖u‖₂ ≤ B. *Reason:* if φ_R(z) has a non-finite entry, u = 0; otherwise u = v·min(1, B/‖v‖) with ‖u‖ = min(‖v‖, B). (Code: `clip_rows`. In floating point, ‖u‖ ≤ B(1 + O(2⁻⁵²)); see known-gaps.md G-FP2.)

**Step 2 (strata are per-record).** stratum(z) depends only on y and on the fixed rule from A_R (label for binary; `searchsorted(edges_R, y, side="right")` for regression). It takes values in {0,…,K−1} for every record in the universe (binary labels in {0,1}; `searchsorted` on 3 edges returns 0..3, NaN → 3). So a := stratum(z), b := stratum(z') are well defined, and q(F) has the same shape (K, K×d) for every F.

**Step 3 (decomposition).** q is a sum over records: q(F) = Σ_{w ∈ F} (e_{stratum(w)}, e_{stratum(w)} ⊗ clip_B φ_R(w)). Hence q(F') − q(F) = (e_b − e_a, e_b ⊗ u' − e_a ⊗ u), with u = clip_B φ_R(z), u' = clip_B φ_R(z'). All other records cancel exactly (exact arithmetic).

**Step 4 (same stratum, a = b).** Δn = 0. ΔΣ has one non-zero row, u' − u, so ‖ΔΣ‖_F ≤ ‖u'‖ + ‖u‖ ≤ 2B.

**Step 5 (cross stratum, a ≠ b).** Δn = e_b − e_a, ‖Δn‖₂ = √2. ΔΣ has rows −u (row a) and u' (row b), so ‖ΔΣ‖_F = √(‖u‖² + ‖u'‖²) ≤ √2 B.

**Step 6 (sensitivities).** Over both cases: Δ_n := sup ‖Δn‖₂ = √2 and Δ_Σ := sup ‖ΔΣ‖_F = max(2B, √2B) = 2B. For the joint, whitened query W q with W = diag(σ_c⁻¹ I_K, σ_Σ⁻¹ I_{Kd}):
* case a = b: ‖W Δq‖ ≤ 2B/σ_Σ = 1/c;
* case a ≠ b: ‖W Δq‖² ≤ 2/σ_c² + 2B²/σ_Σ² = 1/c² + 1/(2c²), so ‖W Δq‖ ≤ √(3/2)/c.
Hence μ := sup ‖W Δq‖ ≤ √(3/2)/c.

## Part II — Each release

**Step 7 (exact Gaussian profile).** (Balle & Wang 2018, Thm 8.) For f with ℓ2 sensitivity Δ, M(F) = f(F) + N(0, σ² I) is (ε, δ)-DP iff δ ≥ δ_G(ε; Δ/σ) := Φ(Δ/(2σ) − εσ/Δ) − e^ε Φ(−Δ/(2σ) − εσ/Δ). The right side depends on Δ/σ only and is increasing in Δ/σ. (Rationale used here: for any adjacent pair the privacy loss is one-dimensional along f(F) − f(F'), with distribution N(η²/2, η²), η = ‖f(F) − f(F')‖/σ ≤ Δ/σ.)

**Step 8 (count release).** Δ_n/σ_c = √2/(√2 c) = 1/c. **Sum release.** Δ_Σ/σ_Σ = 2B/(2Bc) = 1/c. (Here the Frobenius norm is the ℓ2 norm of the flattened K×d matrix, matching i.i.d. per-entry noise.)

**Step 9 (numerical check).** For δ = 1e-5: δ_G(ε; 1/c) = 7.101e-9 (ε = 0.25), 4.114e-8 (ε = 1), 6.845e-7 (ε = 4), all ≤ δ. So each release is (ε, δ)-DP for these (ε, δ). (Needed because the textbook proof of the classic calibration, Dwork & Roth 2014 Thm A.1, assumes ε < 1. Verified three independent ways: `verify_delta.py`.)

## Part III — Composition

**Step 10 (basic composition).** The two releases use independent noise and neither depends on the other's output. By basic composition (Dwork & Roth 2014, Thm 3.16), (ñ, Σ̃) is (2ε, 2δ)-DP.

**Step 10′ (joint, tighter).** (ñ, Σ̃) = q(F) + N(0, diag(σ_c² I, σ_Σ² I)). Multiplying by W is a bijective post-processing in both directions, so (ñ, Σ̃) and W(ñ, Σ̃) = W q(F) + N(0, I) have the same privacy profile. By Step 6 and Step 7 the latter is (ε', δ_G(ε'; μ))-DP for every ε' ≥ 0, with μ ≤ √(3/2)/c. Numerical values in statement.md (Remark).

## Part IV — Post-processing

**Step 11 (nothing else reads F).** In `cmr_replacement`, F is read only to compute q(F) (Steps 2–3), after which the code deletes the intermediate arrays; every subsequent quantity is a function of (ñ, Σ̃), A_R, n_f, public hyperparameters and ω.

**Step 12 (post-processing steps).** k = Alloc(max(ñ, 0), n_f) (uniform fallback if all ≤ 0; largest remainder); for each s with k_s > 0 and G_s present: pool P_s ~ G_s(ω) of size max(500, 20 k_s), target μ_s = (Σ̃_s + κ φ̄(P_s)) / (max(ñ_s, 0) + κ + 10⁻¹²), κ = 2c; tilt weights w(P_s, μ_s, γ); S_s = sample k_s from P_s without replacement with weights w (using ω). Each is a measurable function of (ñ, Σ̃, A_R, n_f, ω).

**Step 13 (training).** θ = A(φ_R(R ∪ S)) with a fixed seed: a function of S and A_R.

**Step 14 (conclusion).** θ = H(ñ, Σ̃, ω) with H not depending on F, and ω independent of F and of the mechanism's noise. By the post-processing property of (ε, δ)-DP (applied conditionally on ω and integrated, or treating ω as part of H's internal randomness), θ is (2ε, 2δ)-DP — and, by Step 10′, (ε_J, δ_J)-DP on the joint profile. ∎

## What the proof does not use or establish

* It does not use the tests. The tests (assumptions.md) check that the code matches Steps 1–3, 6, 8, 11 on random and adversarial cases; they are not part of the proof.
* It is stated in exact arithmetic with an ideal Gaussian sampler.
* It is for one request.

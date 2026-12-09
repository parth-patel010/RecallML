# Assumptions → code → test

Test paths are relative to `tests/`. "untested" means no automated check exists. Code locations refer to the commit containing this packet.

| # | Assumption (used in proof step) | Code (file:function) | Test |
|---|---|---|---|
| A1 | Encoder φ_R (levels, means, sds) is fit on R only (Steps 1, 3) | `recallml/synth.py:CMRArtifacts.__init__` → `recallml/preprocess.py:Encoder.fit` | `test_cmr_independence.py::test_cmr_artifacts_byte_identical_under_replace_one` (SHA-256 of all artefacts, binary + regression, with a power check that a pool-fit encoder changes) |
| A2 | Regression target scaling (μ_y, s_y) from R only (Step 1) | `synth.py:CMRArtifacts.__init__` | same as A1 (digest includes μ_y, s_y) |
| A3 | Strata rule from R only: binary = label; regression = `searchsorted` on R's quartiles (Step 2) | `synth.py:strata`; `CopulaGenerator.fit` sets `edges`; `cmr_replacement` passes `cop.edges` | A1 digest (edges); `test_prop1_sensitivity.py::test_cmr_strata_use_retain_only_edges` |
| A4 | Clip bound B from R only (Steps 1, 8) | `synth.py:CMRArtifacts.__init__` (95th pct of ‖φ_R‖ on R) | A1 digest (B) |
| A5 | Generators G_s fit on R only (Step 12) | `synth.py:CopulaGenerator.fit` via `CMRArtifacts` | A1 digest (sorted marginals, Cholesky factors, prior) |
| A6 | Clip is per-record ℓ2 on the whole φ vector (incl. standardised target for regression); output norm ≤ B (Step 1) | `synth.py:clip_rows` | `test_synth.py::test_clip_rows`; `test_prop1_sensitivity.py::test_clip_is_per_record_l2_and_includes_regression_target` |
| A7 | Non-finite rows map to 0, so the norm bound holds for every input (Step 1) — **fixed 9 Dec** | `synth.py:clip_rows` | `test_prop1_sensitivity.py::test_nonfinite_rows_map_to_zero_and_bad_labels_are_rejected`; NaN case in the property test |
| A8 | Stratum index in {0..K−1}; binary labels ∈ {0,1}; release shape fixed by R (Step 2) — **fixed 9 Dec** (out-of-domain labels rejected before noise) | `synth.py:forget_aggregates` | `test_nonfinite_rows_map_to_zero_and_bad_labels_are_rejected`; shape check in `test_noise_scales_use_stated_sensitivity_and_shapes_are_data_independent` |
| A9 | Un-noised release has Δ_n ≤ √2, Δ_Σ ≤ 2B, whitened joint ≤ √(3/2)/c under replace-one, incl. cross-stratum moves and clipped outliers (Steps 3–6) | `synth.py:forget_aggregates` | `test_prop1_sensitivity.py::test_sensitivity_bound_on_random_adjacent_pairs` (400 random adjacent pairs per task; cases: pool record, outlier with unseen category, forced cross-stratum, NaN); tightness: `test_sum_bound_is_attained_up_to_constant` |
| A10 | Noise std uses the stated Δ: σ_c = gaussian_sigma(√2), σ_Σ = gaussian_sigma(2B); mean 0; independent draws (Step 8, 10) | `synth.py:forget_aggregates`, `gaussian_sigma` | `test_prop1_sensitivity.py::test_noise_scales_use_stated_sensitivity_and_shapes_are_data_independent`; `test_synth.py::test_dp_aggregates_and_sigma` |
| A11 | Exact δ of each release ≤ δ at every ε used (Step 9) | `synth.py:gaussian_exact_delta` | `test_synth.py::test_gaussian_calibration_is_dp_for_all_eps_used`; `test_prop1_sensitivity.py::test_exact_delta_matches_independent_implementations` (vs mpmath closed form and privacy-loss integral) |
| A12 | Joint accounting μ = √(3/2)/c and its ε, δ values (Step 10′) | `synth.py:cmr_joint_mu`, `cmr_joint_delta`, `cmr_joint_epsilon` | `test_prop1_sensitivity.py::test_joint_accounting` |
| A13 | F is read only to compute q(F); nothing after the releases reads F (Step 11) | `synth.py:cmr_replacement` (`del PhiF, stF`) | `test_cmr_independence.py::test_cmr_output_depends_on_F_only_through_dp_aggregates` (constant releases ⇒ byte-identical output for F, F'; power check) |
| A14 | Post-processing (clamp, allocation to public n_f, shrinkage κ = 2c, pools, tilt, sampling, skipping strata without G_s) uses only releases, A_R, n_f, hyperparameters, ω (Step 12) | `synth.py:cmr_replacement`, `allocate`, `tilt_weights` | A13 test; `test_synth.py::test_allocate_sums_to_total`; `test_cmr_independence.py::test_cmr_replacement_is_raw_and_sized` |
| A15 | The size n_f of F is public; replace-one adjacency (Steps 3, 12) | `cmr_replacement(n_f=…)`; caller passes `len(F_idx)` in `experiments/run_experiments.py:build_replacements` | untested (by definition of the model) |
| A16 | CMR+retrain trains on φ_R(R ∪ S) with a fixed seed and fixed hyperparameters (Step 13) | `experiments/run_experiments.py:run` (`XRS_R`, `MD.make_model(fam, task, seed)`) | untested directly (harness code); A1 covers φ_R |
| A17 | Randomness ω and noise independent of F's contents (Steps 10, 14) | `run_experiments.py:run` (`default_rng([seed, config, 2026])`, consumed before CMR only by RS-Random / RS-Copula draws whose counts depend on R, n_f) | untested (argued in `proposition-audit.md` §6) |
| A18 | Randomness **secret** from the adversary (Steps 10, 14) | — | **not met by the benchmark** (seeds are public for reproducibility); a deployment must use secret entropy. untested |
| A19 | Ideal Gaussian sampler (Steps 7–10) | numpy `Generator.normal` | **not met** (float sampler, Mironov 2012). untested |
| A20 | Exact arithmetic in q (Steps 1, 3) | float64 `norm`, `sum` | **not met** strictly (Casacuberta et al. 2022). untested |
| A21 | One request (Step 14 scope) | — | untested; repeated requests not analysed |

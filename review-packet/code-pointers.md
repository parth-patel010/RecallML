# Code pointers

Line numbers are for the commit containing this packet (`recallml/synth.py`).

## Formal path (`recallml/synth.py`)

* `strata` (l. 19): binary → `y.astype(int)`; regression → `np.searchsorted(edges, y, side="right")`. `edges=None` (quantiles of the given y) is used **only** when fitting on R (`CopulaGenerator.fit`); `cmr_replacement` always passes `cop.edges`.
* `CopulaGenerator.fit` (l. 58): per-stratum copulas from R; strata with < 5 retain rows get no generator (`self.per` lacks them).
* `gaussian_sigma` (l. 126): classic calibration Δ·√(2 ln(1.25/δ))/ε.
* `gaussian_exact_delta` (l. 130): Balle–Wang Thm 8 closed form (scipy `ndtr`).
* `cmr_joint_mu`, `cmr_joint_delta`, `cmr_joint_epsilon` (l. 139–162): joint accounting (new 9 Dec).
* `clip_rows` (l. 165): non-finite rows → 0 (new 9 Dec); per-row ℓ2 rescale `Phi * min(1, B / max(‖Phi‖, 1e-12))`.
* `forget_aggregates` (l. 177): domain check (new 9 Dec), clip, `bincount(minlength=K)`, per-stratum sums, then two `rng.normal` draws with σ_c = `gaussian_sigma(√2, …)`, σ_Σ = `gaussian_sigma(2B, …)`. **The only function that touches F's values.**
* `allocate` (l. 204): clamp, uniform fallback, largest remainder to `total`.
* `tilt_weights` (l. 216): L-BFGS on the max-entropy dual with ridge γ.
* `phi_matrix` (l. 252), `CMRArtifacts` (l. 257): retain-only artefacts; `digest()` for the independence test.
* `cmr_replacement` (l. 300): computes strata and φ for F, calls `forget_aggregates`, then `del PhiF, stF` (l. 309); κ = σ_Σ/B (l. 311); skip strata with k = 0 or no generator (l. 315).

## Harness (`experiments/run_experiments.py`)

* `build_replacements` (l. 80): RS-Random, RS-Copula, then CMR variants in order `cmr`, then (ablation cells only) `cmr_nodp`, `cmr_eps0.25`, `cmr_eps4`, all on one rng; the leaky `gradmatch` ablation reads F's gradients (not covered by Prop. 1).
* `run` (l. 196): `rng = np.random.default_rng([seed, CONFIG_CODE[cname], 2026])` per (family, forget config).
* CMR+retrain: `enc_R = art.encoder` (l. 260); `XRS_R = vstack([XR_R, enc_R.transform(fS)])` (l. 282); `MD.make_model(fam, task, seed).fit(XRS_R, yRS)` (l. 284).
* CMR fast (`rs_cmr_fast`) uses the original model and the pool encoder: **not covered**.

## Accounting in the paper

* `experiments/analyze.py` (search "dpexactdelta", "dpjoint"): generates `\RDpexactdelta*` and `\RDpjoint*` macros in `paper/generated/numbers.tex`.

* `recallml/accounting.py`: per-request zCDP cost, lifetime accountants, `PrivacyLedger`, `accounted_cmr_replacement`.
* `recallml/dgauss.py`: exact discrete Gaussian (CKS Algorithms 1–3); `calibrated_variance` (certified rational variance, 15 Dec).
* `recallml/synth.py:_clip_rows_safe`, `integer_rows`, `integer_query`, `discrete_variances`, `_forget_aggregates_discrete`: hardened release (`sampler="discrete"`); `cmr_replacement` size and label checks.
* `experiments/run_experiments.py --sampler discrete`: the benchmark on the hardened path (public seeds); results in `results/raw_discrete/`.
* `experiments/privacy_accounting.py`: accounting tables and the float-vs-discrete sampler comparison.

## Tests

* `tests/test_cmr_independence.py`: artefact digest invariance; output depends on F only through releases.
* `tests/test_prop1_sensitivity.py`: sensitivity property test, tightness, clip semantics, domain fixes, noise scales and shapes, retain-only edges, exact δ vs mpmath, joint accounting.
* `tests/test_synth.py`: clip, σ, allocation, exact-δ ≤ δ.
* `tests/test_accounting.py`: accountants vs mpmath, ledger contract, discrete sampler pmf/moments, integer-release sensitivity.
* `tests/test_discrete_path_audit.py` (15–16 Dec; 16 Dec added: ledger charge ≥ exact ρ in rationals, Prop. 1 implication range, random-dimension/grid sensitivity pairs, discrete Laplace and Bernoulli(exp(−γ)) vs exact laws, `integer_query` stratum check): sampler goodness of fit at 8 variances with tails, randomness interface, certified variances vs mpmath, adversarial grid-snap rows, exact grid-unit sensitivity on adversarial adjacent pairs, float re-entry only after noise, no warnings, label/size checks, ledger charged before the first draw.

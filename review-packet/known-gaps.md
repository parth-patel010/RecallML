# Known gaps and out-of-scope items

## Scope (not claimed)

* **G-S1 Lifetime guarantee only with the ledger (was: per request only; addressed 15 Dec).** Proposition 1 is per request. Corollary L (statement.md) gives a per-individual lifetime zCDP guarantee *if* the `PrivacyLedger` is used with policy "refuse". Remaining conditions: (a) the ledger is trusted, tamper-proof and single-writer (no locking is implemented); (b) subject ids link all of a person's records, otherwise use the dataset-wide scope with an assumed max records per person; (c) once a subject is deleted, their records appear in no later retain set (no concurrent requests against an older snapshot that still contains them); (d) artefacts released before their request are outside the statement. The benchmark itself does not run the ledger (each cell is a single request).
* **G-S2 Replace-one only.** |F| and the identity of F's members are public; add/remove adjacency is not claimed (it would give count sensitivity 1 and sum sensitivity B but require a noisy total for allocation).
* **G-S3 CMR+retrain only.** CMR fast (fine-tune / warm-start from the original model, pool encoder), the leaky gradient-matching ablation and all other unlearning methods are not covered.
* **G-S4 Aggregates are kept by design.** The proposition bounds what θ reveals about one record of F. It does not say that F's influence is removed; θ is not distributed as A(R). If the intent is to remove a cohort's collective influence, full retraining on R is the right tool.
* **G-S5 Conditioning on R.** The guarantee is conditional on R; it says nothing about the privacy of R's records.

## Implementation (not hardened)

* **G-FP1 Floating-point Gaussian sampler: closed on the hardened path, open in the benchmark.** numpy's `Generator.normal` is not a DP-safe sampler (Mironov, CCS 2012). `sampler="discrete"` uses the exact discrete Gaussian of Canonne, Kamath & Steinke (integer/rational arithmetic, OS CSPRNG; `recallml/dgauss.py`). The benchmark keeps the float sampler, so the ideal-sampler caveat still applies to every benchmark number. Utility of CMR+retrain with the discrete sampler: within 0.04 pp of the float sampler on all 6 linear cells (5 seeds; no CI excludes zero).
* **G-FP2 Floating-point clipping and summation.** `clip_rows` gives ‖u‖ ≤ B(1 + O(ulp)); float64 summation of n_f rows is order-dependent, and its sensitivity under replace-one can exceed 2B (Casacuberta, Shoemate, Vadhan & Wagaman, CCS 2022, treat exactly this bounded-DP sum case). Closed on the hardened path: `integer_rows` snaps clipped rows to a public grid and enforces the norm bound in exact integer arithmetic, so the sums are exact integers with sensitivity ≤ 2M. Open for the benchmark's float path; the proposition is stated in exact arithmetic.
* **G-R1 Seeds are public in the benchmark.** All randomness is derived from published seeds for reproducibility. So the benchmark runs evaluate the mechanism's behaviour; they are not private releases. The hardened path draws its noise from `secrets.SystemRandom` by default (a seeded `random.Random` is accepted for tests only).
* **G-R2 Shared stream across ablation variants.** In ablation cells, `cmr_nodp`, `cmr_eps0.25` and `cmr_eps4` run on the same rng after `cmr`; the number of draws consumed by `cmr`'s post-processing depends on its noisy counts. The variants are therefore not independent releases of one another. Each would be deployed alone, so the per-variant statement is unaffected. Not changed (it would alter ablation outputs).
* **G-T1 Timing.** Wall-clock time is recorded; timing side channels are outside the model. The discrete sampler's running time depends on the noise draws (rejection sampling) but not on the query value; the rest of the pipeline (tilt, training) is not constant-time.
* **G-L1 Ledger accounting is zCDP, not exact.** The ledger uses zCDP + CKS conversion because it is valid for both samplers; for the ideal sampler the exact GDP curve is tighter (3.38 vs 3.66 after 10 requests at ε=1). Not tightened on purpose.

## Minor / documented behaviours

* **G-M1 Strata without a retain generator** (< 5 retain rows) are skipped, so |S| < |F| is possible. Privacy-neutral (depends on R and the releases only). Not triggered in the benchmark.
* **G-M2 Binary labels are truncated by `astype(int)`.** A label like 0.7 maps to stratum 0. It is a deterministic per-record rule, so the sensitivity bound holds, but such records are outside the stated universe. NaN / negative / ≥ 2 labels are now rejected (9 Dec fix).
* **G-M3 The 2B bound may be loose** by a constant on real data, since one-hot coordinates are non-negative and exactly antipodal clipped rows may not exist. The joint remark is not affected in its worst case (cross-stratum).

## Fixed on 9 Dec 2026

* **Fixed G1 (non-finite features).** Previously a NaN/inf feature made Σ NaN; now such rows contribute 0.
* **Fixed G2 (label domain).** Previously an out-of-range binary label silently enlarged the count vector; now rejected before noise.
* Neither fix changes any benchmark output (byte-identical replacement sets on all three datasets, checked).

## Addressed on 15 Dec 2026

* Repeated-request accounting (basic, advanced, zCDP, exact GDP), per-individual / dataset-wide budget ledger with refuse/flag policies, and a hardened discrete-Gaussian release path. No benchmark number changed (the default path is byte-identical; test `test_discrete_release_shapes_scale_and_default_path_unchanged`).

## What the tests are

Byte-identical artefact tests, the constant-release test and the sensitivity property test are **regression / property tests of the proof's premises**. They search for counterexamples; they do not prove DP.

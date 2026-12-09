# Known gaps and out-of-scope items

## Scope (not claimed)

* **G-S1 Per request only.** The bound is for one deletion request. Repeated requests that touch the same individuals (or overlapping F's, or the same R) compose; no lifetime budget is stated. *Next audit item.*
* **G-S2 Replace-one only.** |F| and the identity of F's members are public; add/remove adjacency is not claimed (it would give count sensitivity 1 and sum sensitivity B but require a noisy total for allocation).
* **G-S3 CMR+retrain only.** CMR fast (fine-tune / warm-start from the original model, pool encoder), the leaky gradient-matching ablation and all other unlearning methods are not covered.
* **G-S4 Aggregates are kept by design.** The proposition bounds what θ reveals about one record of F. It does not say that F's influence is removed; θ is not distributed as A(R). If the intent is to remove a cohort's collective influence, full retraining on R is the right tool.
* **G-S5 Conditioning on R.** The guarantee is conditional on R; it says nothing about the privacy of R's records.

## Implementation (not hardened)

* **G-FP1 Floating-point Gaussian sampler.** numpy's `Generator.normal` is not a DP-safe sampler; low-order bits can leak (Mironov, CCS 2012). A deployment needs e.g. a discrete Gaussian or snapping-style sampler.
* **G-FP2 Floating-point clipping and summation.** `clip_rows` gives ‖u‖ ≤ B(1 + O(ulp)); float64 summation of n_f rows is order-dependent, and its sensitivity under replace-one can exceed 2B (Casacuberta, Shoemate, Vadhan & Wagaman, CCS 2022, treat exactly this bounded-DP sum case). Not fixed; the proposition is stated in exact arithmetic.
* **G-R1 Seeds are public in the benchmark.** All randomness is derived from published seeds for reproducibility. So the benchmark runs evaluate the mechanism's behaviour; they are not private releases. A deployment must draw noise from secret entropy.
* **G-R2 Shared stream across ablation variants.** In ablation cells, `cmr_nodp`, `cmr_eps0.25` and `cmr_eps4` run on the same rng after `cmr`; the number of draws consumed by `cmr`'s post-processing depends on its noisy counts. The variants are therefore not independent releases of one another. Each would be deployed alone, so the per-variant statement is unaffected. Not changed (it would alter ablation outputs).
* **G-T1 Timing.** Wall-clock time is recorded; timing side channels are outside the model.

## Minor / documented behaviours

* **G-M1 Strata without a retain generator** (< 5 retain rows) are skipped, so |S| < |F| is possible. Privacy-neutral (depends on R and the releases only). Not triggered in the benchmark.
* **G-M2 Binary labels are truncated by `astype(int)`.** A label like 0.7 maps to stratum 0. It is a deterministic per-record rule, so the sensitivity bound holds, but such records are outside the stated universe. NaN / negative / ≥ 2 labels are now rejected (9 Dec fix).
* **G-M3 The 2B bound may be loose** by a constant on real data, since one-hot coordinates are non-negative and exactly antipodal clipped rows may not exist. The joint remark is not affected in its worst case (cross-stratum).

## Fixed on 9 Dec 2026

* **Fixed G1 (non-finite features).** Previously a NaN/inf feature made Σ NaN; now such rows contribute 0.
* **Fixed G2 (label domain).** Previously an out-of-range binary label silently enlarged the count vector; now rejected before noise.
* Neither fix changes any benchmark output (byte-identical replacement sets on all three datasets, checked).

## What the tests are

Byte-identical artefact tests, the constant-release test and the sensitivity property test are **regression / property tests of the proof's premises**. They search for counterexamples; they do not prove DP.

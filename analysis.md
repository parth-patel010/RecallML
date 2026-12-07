# RecallML — project analysis

*Author: Parth Patel. Written alongside the paper; numbers cited here come from `results/summary/` (see README).*

## 1. What the spec gets right (strengths)
- **Separate evidence levels.** Behavioural (attacks/metrics), data-level (exact retrain/SISA provenance) and formal (certificates/DP) evidence are kept apart. This is the main idea in the spec that most published unlearning work does *not* do. It matches how auditors and regulators (GDPR Art. 17, NIST AI RMF) reason about evidence.
- **No "100% forgotten" claims.** Every result is reported relative to a retrain reference *and* a seed noise floor. That is the honest comparator.
- **Modular engines.** A tabular engine, an LLM engine, RecallSynth and a verification engine behind one control plane. Tabular work can ship and be validated first, without GPUs.
- **Verification is the product.** A reproducible, signed-off report (dataset hashes, splits, attacks, CIs) is more defensible than yet another unlearning algorithm.

## 2. Gaps in the spec
- **No precise threat model.** The spec does not say what the adversary sees (scores only? model weights? before/after pairs?). We fixed it to black-box scores plus shadow data and listed difference attacks as out of scope.
- **"Forgetting" is undefined for cohorts.** If a whole region is deleted, should the model act as if the region never existed (retrain), or keep population-level knowledge? These are different targets. RecallSynth-CMR makes the second one explicit and bounds it per individual.
- **Tabular retraining is cheap.** The ≥2× speed gate is easy to pass, but it hardly matters when retraining takes seconds. The practical value on tabular data is auditability, not speed.
- **LLM claims need a GPU budget that does not exist yet.** TOFU/MUSE/WMDP need at least a 7B model for credible numbers. The RTX 4050 (6 GB) allows only ≤1B models with LoRA. LLM results are therefore a protocol only.
- **Synthetic replacement can leak.** A generator fit on F, or matched to F's gradients, can re-encode F. The spec needed a rule, which we adopted: never fit on F; F enters only through DP aggregates.

## 3. Risks
| Risk | Severity | Mitigation in this work |
|---|---|---|
| Over-claiming forgetting from weak attacks | High | Two attacks incl. offline LiRA, reference + noise floor, CIs, explicit "behavioural only" labels |
| Untuned baselines look artificially bad | Medium | Hyperparameters fixed a priori; stated in paper |
| CMR misunderstood as "removes cohort influence" | High | Proposition scoped to per-individual; limitations section says to use retrain for collective withdrawal |
| Encoder fit on pool leaks F | Low–Medium | Disclosed; shared by all methods incl. reference |
| Dataset deviations (subsampling, OpenML mirror) | Low | Hash subsamples, checksums, stated in paper |

## 4. Novelty (see `novelty.md` for the full search)
The closest work is replacement/repair data for unlearning (UNSIR, Bad Teacher/SCRUB, Hatua Multi-GAN, QuickDrop/DDM gradient-matching distillation, Pan et al. 2024, exponential-tilted unlearning 2026). What we believe is new:
1. Replacement data drawn from a **retain-only** generator and **exponentially tilted toward DP-released forget-set aggregates**, with a per-individual (2ε, 2δ) guarantee for the resulting retrained model, obtained by post-processing.
2. An **assurance-graded verification report** that keeps behavioural, data-level and formal evidence separate, with paired CIs against a retrain reference and a seed noise floor.
3. An empirical characterisation of *when* CMR helps (label-skewed cohort deletion) and when it does not (random deletion, balanced cohorts).

## 5. Research question
*Can unlearning outcomes be verified at graded levels of assurance on standard tabular benchmarks? And when a dense cohort is deleted, can DP-aggregate-matched synthetic replacement preserve population-level utility while keeping per-individual membership signal at the retrain level?*

## 6. Contributions (as written in the paper)
- C1 The RecallML verification framework and report format (assurance levels, reference + noise floor, paired CIs).
- C2 RecallSynth-CMR with Proposition 1.
- C3 A 5-seed benchmark over 3 datasets × 3 model families × 4 forget configurations × 13+ methods, with ablations.
- C4 Programmatic acceptance gates with an honest pass/fail table.

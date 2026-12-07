# Strict self-review (NeurIPS-style) and resulting fixes

*Reviewer stance: a sceptical NeurIPS Datasets & Benchmarks / main-track reviewer. Written 7 Dec 2026 (IST) after the 5-seed run.*

## Summary of the submission
A verification framework for tabular unlearning (retrain reference + seed noise floor, paired CIs, loss and offline-LiRA MIAs, assurance levels), a DP-aggregate-tilted synthetic replacement method (RecallSynth-CMR) with a per-individual post-processing bound, and a 3×3×4×5-seed CPU benchmark with acceptance gates.

## Scores (honest, pre-fix → post-fix)
- Soundness: 2 → 3. Claims now match the evidence. The remaining weakness is the attack strength.
- Significance: 2. Small tabular data; retraining is cheap; the main hypothesised method benefit is not significant.
- Novelty: 2–3. The combination (retain-only generator + DP aggregates + I-projection + per-individual bound) appears new (`novelty.md`); every component is known.
- Clarity: 3.
- Recommendation: **weak reject at a main venue in the current form; suitable for a workshop / arXiv preprint.** The honest negative result and the reproducible verification protocol are the strongest parts.

## Major issues found, and what was done

| # | Issue | Fix |
|---|---|---|
| M1 | An early draft (based on a 1-seed smoke run) suggested CMR *helps* on the fraud cohort. At 5 seeds the effect is +4.5 ± 12.6 pp, not significant (0/9 cohort cells). | Rewrote the abstract, intro, results and novelty.md (C3) to report this as **not established**. Added automatically computed significance counts (`\RRscmrretrainCohortsigbetter` etc.). |
| M2 | `check_paper.py` was effectively vacuous: it only scanned `recallml.tex`, not the `\input` sections, and its `%` comment-stripping deleted everything after `2\%`. | It now expands `\input` recursively and only strips unescaped `%`. It strips layout widths, and the allow-list is limited to design constants plus one data fact (0.17% fraud rate). It re-derives 10 macros (LiRA, ΔUtil, cohort utility) from the raw CSV independently of `analyze.py`. |
| M3 | The gate mapping in the first draft was wrong (it treated Gate 1 as the whole tabular scorecard and Gate 3 as LLM benchmarks). | Re-scored against the spec's exact gates: G1 scientific validity (partial: no independent reproduction), G2 model utility (per family), G3 efficiency (per family; memory/cost missing), G4 production and G5 commercial (not started). Table headers, abstract, intro, README and progress log updated. |
| M4 | Weak attacks: offline LiRA with 8 shadows, no difference attacks. A deliberately leaky variant (gradient matching) was not detected. | Reported explicitly as a finding and a limitation. The framework labels all attack-based results "behavioural". This cannot be fixed without online LiRA with many shadows (future work). |
| M5 | Speed gate is near-meaningless when retraining takes ~1 s. | Stated in the results, gates and limitations. Retrain median/max seconds are reported via macros. |
| M6 | The CMR guarantee could be misread as "cohort influence removed". | Proposition scope paragraph and limitations bullet: it is per-individual, conditional on an F-independent encoder (our encoder was fit on the pool, for all methods), and aggregate information is retained by design. |
| M7 | No correction for multiple comparisons; the cohort is different per seed. | Added a Statistics limitation; gate counts are described as descriptive. |

## Minor issues and fixes
- The ablation table's "Speed-up" column was the cohort speed-up but was unlabelled → header changed to "Cohort speed-up".
- The cohort figure had overlapping titles and the legend covered the bars → legend moved below, titles split.
- The LiRA-vs-size figure lacked a legend for MLP-only methods → combined figure legend.
- Overfull tables → `\resizebox`.
- The linear noise floor equals the reference (deterministic convex training) → stated explicitly.
- Added Chen et al. (CCS 2021) for the over-unlearning signature claim; verified via Crossref (bib now 54/54 verified).
- NeurIPS 2023 challenge description softened to what the sources support (distribution comparison of many unlearned vs retrained models).
- Untuned GA/GD/SCRUB → stated in setup and limitations (fixed a priori, deliberately not tuned against the reference).

## Remaining weaknesses (not fixed; listed for the author)
1. No GBDT/XGBoost family and no fast forest unlearner (DaRE/HedgeCut). Gate 1 fails for forests partly because of this.
2. Only 5 seeds; cohort CIs are wide. 10–20 seeds would be needed to test the CMR cohort hypothesis properly.
3. Offline LiRA only; online LiRA with IN models and ≥64 shadows would be the standard of Carlini et al.
4. The DP accounting uses basic composition; RDP/zCDP accounting would give a tighter ε.
5. No LLM results (needs GPU; the protocol is in the paper).

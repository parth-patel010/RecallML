# Novelty search: synthetic / surrogate replacement for machine unlearning

Search date: 7 Dec 2026 (IST). Sources: arXiv API, Semantic Scholar/OpenAlex metadata, Crossref, ACL Anthology,
NDSS, PMLR, and general web search. Queries covered: synthetic data replacement for unlearning, data
substitution, "forget by replacing", amnesiac / relabelling unlearning, distillation-based unlearning
(SCRUB, Bad Teacher), gradient-matching surrogate data, DP plus unlearning, certified unlearning with
surrogate data, exponential tilting / maximum-entropy reweighting for unlearning, and tabular
synthetic-data unlearning. Each work below was checked at its arXiv/DOI/venue page (see
`paper/refcheck/verification.csv`).

## Closest prior work (verified)

| Work | What it does | How RecallSynth-CMR differs |
|---|---|---|
| Graves et al., *Amnesiac Machine Learning*, AAAI 2021 (arXiv 2010.10981) | Relabels forget examples at random and fine-tunes, or undoes the logged updates they caused. | We never relabel or reuse forget records. Replacements come from a retain-only generator. |
| Chundawat et al., *Bad Teacher*, AAAI 2023 (arXiv 2205.08096); Kurmanji et al., *SCRUB*, NeurIPS 2023 (arXiv 2302.09880) | Teacher-student distillation that keeps the student close to the teacher on R and pushes it away on F. | These are baselines in our study (SCRUB-style). They change behaviour; they do not build replacement data or give a data-level bound. |
| Tarun et al., *UNSIR*, TNNLS 2023 (arXiv 2111.08947) | Learns error-maximising noise for the forget class (impair), then repairs on retain data. | The noise is adversarial and class-level. Ours is distribution-preserving and record-level, with DP aggregates. |
| Warnecke et al., *Machine Unlearning of Features and Labels*, NDSS 2023 | Closed-form influence updates that swap given points z for corrected points z̃. | Their z̃ is supplied by the user (a corrected feature or label). We construct the replacement set S from retain data and ε-DP aggregates of F, and we study the cohort-utility versus leakage trade-off. Influence updates could serve as a fast path for our method (future work). |
| Eldan & Russinovich, *Who's Harry Potter?*, 2023 (arXiv 2310.02238) | For LLMs, replaces idiosyncratic tokens with generic alternatives and fine-tunes. | That work is LLM-specific and replaces at the text level, with no privacy accounting. Ours is tabular, record-level and DP-accounted. |
| Pan et al., *Privacy-Preserving Debiasing using Data Augmentation and Machine Unlearning*, 2024 (arXiv 2404.13194) | Alternates unlearning with augmentation so the dataset keeps its size, aimed at debiasing. | Closest in spirit ("replenish removed points"). Their aim is debiasing; replacement is not tied to the forget set's aggregates, and there is no DP accounting or cohort-utility analysis. |
| Hatua, Nguyen & Sung, *Machine Unlearning Using a Multi-GAN Based Model*, AIP Conf. Proc. 2024 (doi 10.1063/5.0234688) | Trains a GAN **on the forget set**, inverts labels, then fine-tunes. | We explicitly forbid fitting any generator on F. That is the design rule this work violates. |
| Dhasade et al., *QuickDrop*, Middleware 2024 (arXiv 2311.15603); Ye et al., *Distilled Datamodel*, 2024 (arXiv 2404.14006) | Gradient-matching (dataset distillation) synthetic sets that act as compact proxies of F for ascent or unlearning. | Their synthetic data is meant to carry F's gradient information. Our "gradmatch" ablation does exactly that, and we treat it as a leakage risk, not a feature. |
| Basaran et al., *Certified Unlearning without Access to Source Data*, ICML 2025 (arXiv 2506.06486) | Uses a surrogate dataset to estimate retain statistics for a certified Newton update. Noise is scaled by the source-to-surrogate distance. | Their surrogate replaces the *retain* data, which is unavailable. Ours replaces the *forget* data, which is deleted. The two are complementary. |
| Domingo-Ferrer, Jebreel & Sánchez, *EUPG*, 2025 (arXiv 2507.04771) | Pre-trains on a DP-protected copy of the data, then fine-tunes on retain data at deletion time. DP covers forgotten individuals by post-processing. | It needs DP preprocessing of the whole dataset at training time. We touch only F, at deletion time, and only through 2 low-dimensional DP releases. |
| Chourasia & Shah, *Forget Unlearning*, ICML 2023 (arXiv 2210.08911) | Deletion-privacy definitions via noisy gradient descent; unlearning as post-processing. | We use the same post-processing logic but apply it to a data-replacement mechanism, not to noisy GD. |
| Chae, Kim & Kim, *Exponential-Tilted Unlearning*, Findings of EMNLP 2026 | An inference-time KL I-projection of an LLM's next-token distribution that caps the forget-token mass. | Same mathematics (exponential tilting), different object. They tilt the model's output distribution at inference. We tilt a retain-only generator's sampling distribution to match DP aggregates and build training data. |

We found no prior work that combines all of the following:

1. **Replacement data built without fitting anything on F.** A generator is fit on the retain set R only.
2. **ε-DP aggregates as the only channel from F.** We release per-stratum counts and clipped feature sums of F, then take a maximum-entropy exponential-tilting (KL I-projection) of the retain generator's candidate pool toward those aggregates.
3. **An assurance split.** Retraining on R ∪ S gives a *formal* per-individual (ε,δ)-DP bound for forgotten records, by post-processing. A cheap fast path (fine-tune or warm-start from the original model) gives only *behavioural* evidence. For strictly convex models the fast path converges to the same optimum, up to optimiser tolerance.
4. **Evaluation on cohort deletion versus random deletion.** We measure cohort-level utility, LiRA membership inference, and distance-to-closest-record leakage audits. A gradient-matching ablation shows what happens when F's contribution is copied too faithfully.

## What is new in this paper (claims we make)

- **C1 (method):** RecallSynth-CMR (Contribution-Matched Replacement), as defined in points 1 and 2 above.
- **C2 (guarantee):** For the retrain variant, the released model depends on each forgotten record only through a (2ε, 2δ)-DP mechanism, by basic composition and post-processing. This is a statement about the forgotten individuals relative to the retain set. It is *not* a claim that the forget set's influence is fully removed: aggregate, population-level information is retained by design.
- **C3 (empirical):** An honest characterisation over 5 seeds with 95% paired CIs. **Result: the hypothesised cohort-utility benefit of CMR is not established.** CMR+retrain beat the retrain reference significantly in 0 of 9 cohort cells and was significantly worse in 0 of 9. The largest point estimate is the fraud-heavy Credit-Card cohort with a random forest (+4.5 ± 12.6 pp vs retrain; +4.2 ± 11.6 pp vs untilted copula replacement). The variance is large because only some seeds produce a cohort the reference gets wrong. What CMR does show is utility and LiRA at the reference in most cells, with a formal per-individual bound that no other approximate method here has. A deliberately leaky gradient-matching variant was *not* detected by our black-box attacks, which supports relying on the formal argument rather than on attacks.
- **C4 (framework):** The RecallML verification report keeps behavioural, data-level and formal evidence separate, and it never reports "100% forgotten".

## What is *not* new (stated explicitly in the paper)

- Gaussian copulas (SDV), the Gaussian mechanism, exponential tilting and I-projection (Csiszár 1975), SISA, Newton-step removal, gradient ascent/difference, SCRUB and LiRA are all prior work. We use them as components or baselines.
- The idea of "replenishing" removed data (Pan et al. 2024) and of DP via post-processing for unlearning (EUPG 2025; Chourasia & Shah 2023) also exists. Our novelty is the specific combination above, plus the cohort-deletion analysis.

## Residual risk to the novelty claim

The literature moves fast and some workshop papers are not indexed. Before submission, re-run the
search, with extra attention to 2026 venues: ICLR 2026, ICML 2026, NeurIPS 2026, SaTML 2026 and
PETS 2026.

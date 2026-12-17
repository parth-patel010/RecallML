# RecallML — external review packet for Proposition 1 (RecallSynth-CMR)

*Prepared 9 Dec 2026 (IST) at commit following `a0e39a1`. Repository: <https://github.com/parth-patel010/RecallML>.*

## What we are asking you to review

One claim: **Proposition 1** of the RecallML paper — that the model produced by *CMR+retrain* for a single deletion request is (2ε, 2δ)-differentially private with respect to the contents of any one record of the forget set F, conditional on the retain set R and the public size |F|, under replace-one adjacency. Plus a tighter joint accounting given as a remark.

We would like you to check, in order of priority:

1. The **sensitivity** derivation (proof steps 1–6): count √2, sum 2B, joint whitened √(3/2)/c, including cross-stratum moves and clipping.
2. That the **code implements the mechanism the proof analyses** (assumptions.md maps each assumption to a function and a test). In particular, that nothing reads F outside `forget_aggregates` in the formal path.
3. The **calibration and composition** steps (proof steps 7–10), and the exact-δ numbers.
4. Whether the **scope and caveats** (known-gaps.md) are stated honestly and completely.

Specific questions are in `questions-for-reviewer.md`.

## Files

| File | Content |
|---|---|
| `statement.md` | The proposition, definitions and the tighter remark, self-contained |
| `proof.md` | Full proof, step-numbered |
| `assumptions.md` | Numbered assumptions → code (file:function) → test (or "untested") |
| `code-pointers.md` | Where to look in the code, with line-level notes |
| `known-gaps.md` | What the proposition does not cover, and what is not hardened |
| `questions-for-reviewer.md` | Pointed questions |
| `verify_delta.py` | Independent numerical check of every δ in the paper (mpmath; optional `dp_accounting`) |
| `review-packet.pdf` | All of the above in one PDF (rebuild: `python3 review-packet/build_pdf.py`) |
| `verify_delta_output.txt` | Output of `verify_delta.py` on 9 Dec 2026 (with dp_accounting 0.7.0) |

The longer audit narrative is `../proposition-audit.md`; the paper text is `../paper/sections/method.tex` (Proposition 1) and the appendix section "Audit of Proposition 1" in `../paper/sections/appendix.tex`.

## How to run the checks

```bash
pip install numpy scipy pandas scikit-learn mpmath pytest   # torch is needed only for the full suite
python3 -m pytest -q tests/test_prop1_sensitivity.py tests/test_cmr_independence.py
python3 review-packet/verify_delta.py      # needs: pip install dp-accounting (optional third route)
```

## Important framing

* The tests are **regression and property tests of the proof's premises**, not a proof of DP. Passing them shows we found no counterexample on random and adversarial cases.
* The guarantee is about the **mathematical mechanism** with an ideal Gaussian sampler and exact arithmetic. Our implementation uses numpy's floating-point sampler and float64 sums.
* Proposition 1 is **per request**. Since 15 Dec 2026 a per-individual **lifetime** guarantee is stated (statement.md, Corollary L), and it holds only when the budget ledger (recallml/accounting.py) is used. An optional hardened release path (exact discrete Gaussian, integer sums) is in recallml/dgauss.py and synth.py; it was audited end to end on 15 Dec (proposition-audit.md §10; known-gaps.md G-H1–G-H5). The main benchmark tables still come from the floating-point sampler; a full rerun on the hardened path is reported separately.
* CMR keeps aggregate information about F **by design**. The proposition does not say F's influence is removed, and nothing in this work claims perfect or 100% forgetting.

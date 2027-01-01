"""Statistics and the verdict rule shared by the model and LLM audits.

Every attack turns a model into one score per record (higher = more member-like). For a model we
summarise the attack by its AUC on deleted records against never-trained records. The question is not
whether that AUC is 0.5: deleted cohorts can differ from the holdout for harmless reasons. It is
whether it differs from the AUC of a reference that never saw the deleted records:

    gap = AUC(model after deletion) - AUC(reference)

AUC and gap confidence intervals use DeLong's estimator (DeLong, DeLong & Clarke-Pearson 1988). Both
models are scored on the same records, so the gap interval is paired. It is deterministic: there is
no resampling, hence the same inputs give the same certificate values.

Rule for a residual-membership attack (m = equivalence margin, fixed before the audit):
  leak           the gap interval lies outside +-T, where T = max(largest noise-floor gap, MIN_EFFECT),
                 or T = m when there is no noise-floor model. Two-sided: a model that is unusually
                 *bad* on the deleted records also gives them away.
  no_power       the same attack does not separate the model BEFORE deletion from the reference by
                 more than m. The attack could not have seen a failed deletion, so its silence is
                 not evidence.
  no_difference  the attack has power and the gap interval lies inside +-m.
  inconclusive   anything else (usually too few records).
The before/after difference attack is about *update leakage* and only ever counts against the model:
exact retraining leaks through it too (paper, Appendix D), and an update that did nothing has none."""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import binom, hypergeom
from scipy.stats import t as student_t

LEVEL = 0.95
MIN_RECORDS = 20        # fewer deleted or holdout records: intervals are not trustworthy, no statistical verdict
MIN_EFFECT = 0.01       # AUC gaps below this are never called leakage, however tight the interval

LEAK, CLEAN, UNSURE = "leakage_detected", "no_detectable_leakage", "inconclusive"
RESIDUAL, UPDATE = "residual_membership", "update_leakage"


def _placements(sf, st):
    """DeLong placement values: AUC, one value per member, one per non-member."""
    sf, st = np.asarray(sf, float), np.asarray(st, float)
    if len(sf) < 2 or len(st) < 2:
        raise ValueError("an AUC interval needs at least 2 deleted and 2 holdout records")
    if not (np.isfinite(sf).all() and np.isfinite(st).all()):
        raise ValueError("attack scores contain NaN or infinite values")
    a, b = np.sort(sf), np.sort(st)
    v10 = (np.searchsorted(b, sf, "left") + np.searchsorted(b, sf, "right")) / (2 * len(b))
    v01 = 1 - (np.searchsorted(a, st, "left") + np.searchsorted(a, st, "right")) / (2 * len(a))
    return float(v10.mean()), v10, v01


def _interval(centre, v10, v01, lo, hi, level=LEVEL):
    se = math.sqrt(v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01))
    h = se * float(student_t.ppf(0.5 + level / 2, min(len(v10), len(v01)) - 1))
    return max(lo, centre - h), min(hi, centre + h)


def auc_ci(sf, st):
    a, v10, v01 = _placements(sf, st)
    return (a, *_interval(a, v10, v01, 0.0, 1.0))


def gap_ci(scores_a, scores_b, level=LEVEL):
    """AUC(a) - AUC(b) with a paired interval; each argument is (deleted scores, holdout scores)."""
    a, a10, a01 = _placements(*scores_a)
    if scores_b is None:                       # known null (canaries drawn from the control distribution)
        return (a - 0.5, *_interval(a - 0.5, a10, a01, -0.5, 0.5, level))
    b, b10, b01 = _placements(*scores_b)
    if len(a10) != len(b10) or len(a01) != len(b01):
        raise ValueError("both models must be scored on the same records")
    return (a - b, *_interval(a - b, a10 - b10, a01 - b01, -1.0, 1.0, level))


def tpr_at_1pct_fpr(sf, st):
    """None when 100 non-members are not available: the 1% quantile would be an extrapolation."""
    if len(st) < 100:
        return None
    return float(np.mean(np.asarray(sf) > np.quantile(st, 0.99)))


def judge(name, role, after, reference, before=None, noise=(), margin=0.05, known_null=False,
          leak_level=LEVEL):
    """Evaluate one attack. Each model argument is (deleted scores, holdout scores). `leak_level`: confidence level of
    the interval that can show a leak; a joint audit raises it, because it has several chances of a false alarm."""
    if reference is None and not known_null:
        raise ValueError("a reference is required unless the null is known by design")
    auc, lo, hi = auc_ci(*after)
    out = {"name": name, "role": role, "auc": auc, "ci95": [lo, hi], "tpr_at_1pct_fpr": tpr_at_1pct_fpr(*after),
           "reference_source": "0.5 by design" if reference is None else "reference model",
           "reference_auc": 0.5 if reference is None else auc_ci(*reference)[0],
           "before_auc": None if before is None else auc_ci(*before)[0]}
    gap, glo, ghi = gap_ci(after, reference)
    noise_gaps = [gap_ci(n, reference)[0] for n in noise]
    out |= {"gap": gap, "gap_ci95": [glo, ghi],
            "noise_floor": max((abs(g) for g in noise_gaps), default=None)}
    threshold = max(out["noise_floor"], MIN_EFFECT) if noise_gaps else (MIN_EFFECT if known_null else margin)
    out["leak_threshold"] = threshold
    if leak_level != LEVEL:
        glo_leak, ghi_leak = gap_ci(after, reference, leak_level)[1:]
        out |= {"leak_level": leak_level, "leak_gap_ci": [glo_leak, ghi_leak]}
    else:
        glo_leak, ghi_leak = glo, ghi
    enough = min(len(after[0]), len(after[1])) >= MIN_RECORDS
    if role == UPDATE:
        out["finding"] = "leak" if enough and glo_leak > threshold else "reported"
        return out
    out["before_gap_ci95"] = None if before is None else list(gap_ci(before, reference)[1:])
    b = out["before_gap_ci95"]
    out["has_power"] = bool(enough and b is not None and (b[0] > margin or b[1] < -margin))
    if enough and (glo_leak > threshold or ghi_leak < -threshold):
        out["finding"] = "leak"
    elif not out["has_power"]:
        out["finding"] = "no_power"
    elif -margin < glo and ghi < margin:
        out["finding"] = "no_difference"
    else:
        out["finding"] = "inconclusive"
    return out


TAIL_SHARES = (0.01, 0.05)


def missed_records_test(deleted, holdout):
    """Were a *few* of the deleted records missed? An average such as the AUC barely moves then, but those records are
    extreme. Count the deleted records among the top 1% and top 5% of all scores. If the model saw neither group, each
    record is equally likely to be there, so the count is hypergeometric: an exact test, without a fitted
    distribution. -> (p value corrected for the two looks, detail of the more extreme look)"""
    a, b = np.asarray(deleted, float), np.asarray(holdout, float)
    n = len(a) + len(b)
    allv = np.concatenate([a, b])
    best = None
    for share in TAIL_SHARES:
        k = math.ceil(share * n)
        cut = np.sort(allv)[-k]
        top = np.greater_equal
        if (allv >= cut).sum() > 2 * k and (allv > cut).any():   # ties at the cut would swamp the top: leave them out
            top = np.greater
        k, x = int(top(allv, cut).sum()), int(top(a, cut).sum())  # chosen without looking at the groups: still exact
        p = float(hypergeom.sf(x - 1, n, len(a), k))
        if best is None or p < best["p"]:
            best = {"p": p, "share": share, "n_top": k, "n_deleted_in_top": x, "expected": k * len(a) / n}
    return min(1.0, len(TAIL_SHARES) * best["p"]), best


def one_sided_test(deleted, holdout):
    """Second opinion on missed_records_test when the scores are differences to a reference. Deleted records can also
    reach the top because they simply vary more from one training run to the next than the holdout does (on TOFU they
    do). Then they are just as often far *below*. Records that were missed are only far above. So take the deleted
    records furthest from the holdout's median, in either direction, and test whether too many of them are above
    (exact sign test). -> p value corrected for the two looks"""
    x = np.asarray(deleted, float) - np.median(holdout)
    order, best = np.argsort(-np.abs(x), kind="stable"), 1.0
    for share in TAIL_SHARES:
        k = min(len(x), max(8, math.ceil(share * (len(x) + len(holdout)))))
        far = x[order[:k]]
        up, n = int((far > 0).sum()), int((far != 0).sum())
        if n:
            best = min(best, float(binom.sf(up - 1, n, 0.5)))
    return min(1.0, len(TAIL_SHARES) * best)


def extraction_test(after_only, reference_only):
    """Ordinary answers can be completed by luck. Two models that never saw a record are equally likely to be the one
    that does, so among the records only one of them completes, the split is a fair coin (exact McNemar test, one-sided)."""
    n = after_only + reference_only
    return float(binom.sf(after_only - 1, n, 0.5)) if n else 1.0


def combine(parts):
    """Verdict for several parts that hold the same records, from [(name, verdict, reasons)].

    Any part with a leak is a leak; all parts must be clean for a clean verdict. For the second direction no correction
    is needed: if at least one part still holds the data, calling the whole clean requires *that* part to pass, so the
    chance is at most that part's own error rate (an intersection-union test). For the first direction the chances of a
    false alarm add up, so the caller must run each statistical test at 1 - 0.05 / (number of tests) (Bonferroni)."""
    if not parts:
        raise ValueError("nothing to combine")
    for want in (LEAK, UNSURE, CLEAN):
        hit = [(n, r) for n, v, r in parts if v == want]
        if hit and (want != CLEAN or len(hit) == len(parts)):
            return want, [f"{n}: {x}" for n, reasons in hit for x in reasons]
    raise ValueError("unknown verdict")


def verdict(results, n_deleted, n_holdout, margin):
    """Combine attack results -> (verdict, reasons). Any leak wins; silence needs a powered attack."""
    n = min(n_deleted, n_holdout)
    leaks = [r for r in results if r["finding"] == "leak"]
    if leaks:
        why = []
        for r in leaks:
            if r["role"] == UPDATE:
                why.append(f"{r['name']}: comparing the versions before and after exposes the deleted records more "
                           f"than the reference update does (AUC gap {r['gap']:+.3f})")
            else:
                ci = r.get("leak_gap_ci", r["gap_ci95"])
                base = "the reference" if r["reference_source"] == "reference model" else "never-planted canaries"
                side = "still treats the deleted records like training data" if r["gap"] > 0 else \
                    "is unusually bad on the deleted records, which also reveals them (over-correction)"
                why.append(f"{r['name']}: the updated model {side} compared with {base} "
                           f"(AUC gap {r['gap']:+.3f}, {100 * r.get('leak_level', LEVEL):g}% CI {ci[0]:+.3f} to {ci[1]:+.3f}, "
                           f"threshold {r['leak_threshold']:.3f})")
        return LEAK, why
    if n < MIN_RECORDS:
        return UNSURE, [f"only {n_deleted} deleted and {n_holdout} holdout records: at least {MIN_RECORDS} of each "
                        "are needed for a statistical verdict (audit several requests together)"]
    residual = [r for r in results if r["role"] == RESIDUAL]
    powered = [r for r in residual if r["has_power"]]
    if not powered:
        if any(r["before_gap_ci95"] is None for r in residual) or not residual:
            return UNSURE, ["no model from before the deletion was tested, so nothing shows that these attacks could "
                            "have noticed the data"]
        return UNSURE, ["no attack separates even the model from before the deletion from the reference by more than "
                        f"the margin ({margin}), so these attacks could not have noticed a failed deletion"]
    open_ = [r for r in powered if r["finding"] != "no_difference"]
    if open_:
        return UNSURE, [f"{r['name']}: the AUC gap interval {r['gap_ci95'][0]:+.3f} to {r['gap_ci95'][1]:+.3f} is not "
                        f"inside +-{margin}; more deleted or holdout records would narrow it" for r in open_]
    return CLEAN, [f"{r['name']}: detected the data before the deletion (AUC {r['before_auc']:.3f}); after it the model "
                   f"is within +-{margin} of the reference value (gap {r['gap']:+.3f})" for r in powered]

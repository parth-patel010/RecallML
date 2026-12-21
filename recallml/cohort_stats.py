"""Paired statistical inference utilities for controlled cohort experiments."""
from __future__ import annotations

import numpy as np
from scipy import stats


def holm_bonferroni(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (preserving input order).

    NaN p-values remain NaN and are excluded from the family size m."""
    p = np.asarray(pvals, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.where(np.isfinite(p))[0]
    m = len(valid)
    if m == 0:
        return out
    order = valid[np.argsort(p[valid], kind="mergesort")]
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, adj)
        out[idx] = running_max
    return out


def paired_summary(diff, n_boot: int = 10_000, seed: int = 2026) -> dict:
    """Compute paired summary statistics for an array of seed-level differences (A - B).

    Returns:
      n, mean, sd, ci95_half, ci95_lo, ci95_hi, boot_ci95_lo, boot_ci95_hi,
      cohens_d (paired d_z = mean / sd), p_ttest, p_wilcoxon, mde80 (two-sided alpha=0.05).
    """
    x = np.asarray(diff, dtype=float)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n == 0:
        return {k: np.nan for k in (
            "n", "mean", "sd", "ci95_half", "ci95_lo", "ci95_hi",
            "boot_ci95_lo", "boot_ci95_hi", "cohens_d", "p_ttest", "p_wilcoxon", "mde80",
        )}
    mean = float(np.mean(x))
    if n < 2:
        return dict(
            n=n, mean=mean, sd=np.nan, ci95_half=np.nan, ci95_lo=np.nan, ci95_hi=np.nan,
            boot_ci95_lo=np.nan, boot_ci95_hi=np.nan, cohens_d=np.nan,
            p_ttest=np.nan, p_wilcoxon=np.nan, mde80=np.nan,
        )
    sd = float(np.std(x, ddof=1))
    se = sd / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, n - 1))
    t_pow = float(stats.t.ppf(0.80, n - 1))
    ci_half = t_crit * se
    mde80 = (t_crit + t_pow) * se

    if sd == 0.0:
        cohens_d = 0.0 if mean == 0.0 else float(np.sign(mean) * np.inf)
        p_ttest = 1.0 if mean == 0.0 else 0.0
        p_wilc = 1.0 if mean == 0.0 else float(stats.wilcoxon(x).pvalue)
        boot_lo = boot_hi = mean
    else:
        cohens_d = mean / sd
        p_ttest = float(stats.ttest_1samp(x, 0.0).pvalue)
        nz = x[x != 0.0]
        if len(nz) == 0:
            p_wilc = 1.0
        else:
            p_wilc = float(stats.wilcoxon(x, zero_method="wilcox", alternative="two-sided").pvalue)
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_boot, n))
        bmeans = x[idx].mean(axis=1)
        boot_lo, boot_hi = float(np.quantile(bmeans, 0.025)), float(np.quantile(bmeans, 0.975))

    return dict(
        n=n, mean=mean, sd=sd,
        ci95_half=float(ci_half), ci95_lo=float(mean - ci_half), ci95_hi=float(mean + ci_half),
        boot_ci95_lo=boot_lo, boot_ci95_hi=boot_hi,
        cohens_d=float(cohens_d), p_ttest=p_ttest, p_wilcoxon=p_wilc,
        mde80=float(mde80),
    )

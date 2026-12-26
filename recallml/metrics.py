"""Utility, calibration and reference-comparison metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

EPS = 1e-7


def per_example_loss(task, score, y):
    if task == "binary":
        p = np.clip(score, EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (score - y) ** 2


def ece(p, y, n_bins=15):
    """Expected calibration error of the predicted-class confidence (binary)."""
    pred = (p >= 0.5).astype(int)
    conf = np.where(pred == 1, p, 1 - p)
    correct = (pred == y).astype(float)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi) if lo > 0.5 else (conf >= lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def utility(task, score, y, prefix):
    if task == "binary":
        pred = (score >= 0.5).astype(int)
        out = {f"{prefix}_acc": float((pred == y).mean())}
        out[f"{prefix}_f1"] = float(f1_score(y, pred, zero_division=0)) if y.sum() > 0 else float("nan")
        return out
    rmse = float(np.sqrt(np.mean((score - y) ** 2)))
    ss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum((score - y) ** 2)) / ss if ss > 0 else float("nan")
    return {f"{prefix}_rmse": rmse, f"{prefix}_r2": r2}


def calibration(task, score, y):
    if task != "binary":
        return {}
    return {"test_ece": ece(score, y), "test_brier": float(np.mean((score - y) ** 2))}


def reference_distance(task, score, score_ref, prefix, y_scale=1.0):
    """Prediction change vs the retrain reference."""
    if task == "binary":
        agree = float(((score >= 0.5) == (score_ref >= 0.5)).mean())
        return {f"{prefix}_agree_ref": agree, f"{prefix}_absdiff_ref": float(np.mean(np.abs(score - score_ref)))}
    return {f"{prefix}_absdiff_ref": float(np.mean(np.abs(score - score_ref)) / y_scale)}


def auc(member_scores, nonmember_scores):
    s = np.concatenate([member_scores, nonmember_scores])
    lab = np.concatenate([np.ones(len(member_scores)), np.zeros(len(nonmember_scores))])
    if not np.all(np.isfinite(s)):
        s = np.nan_to_num(s, nan=0.0, posinf=1e6, neginf=-1e6)
    return float(roc_auc_score(lab, s))


def tpr_at_fpr(member_scores, nonmember_scores, fpr=0.05):
    thr = np.quantile(nonmember_scores, 1 - fpr)
    return float(np.mean(member_scores > thr))

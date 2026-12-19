"""Membership-inference audits on the forget set.

Members = forget records (members of the ORIGINAL training set), non-members = test
records (never trained on). For a model retrained without the forget set both groups
are non-members, so its AUC is the "chance level" the unlearned model should match.

1. Loss-threshold attack (Yeom et al. 2018): score = -loss.
2. Offline LiRA (Carlini et al. 2022, offline variant): K shadow models trained on
   random halves of a shadow population that excludes every forget candidate and the
   test set (so all shadows are OUT for every target). Per-example Gaussian fit of the
   logit-scaled confidence under OUT; score = one-sided P(phi_OUT < phi_target).
3. Online LiRA (Carlini et al. 2022, online variant; `OnlineLiRA`): K shadow models, each
   trained on the fixed non-target background plus a random half of the targets, with a
   balanced design (every target is IN for exactly K/2 shadows). Per-example Gaussians are
   fit to phi under IN and under OUT; score = log N(phi; mu_in, sd_in) - log N(phi; mu_out, sd_out).
4. Difference (update-leakage) attack in the spirit of Chen et al. (CCS 2021, "When Machine
   Unlearning Jeopardizes Privacy"): the attacker queries the model BEFORE and AFTER
   unlearning. `difference_attack` scores (a) the raw confidence drop phi_before - phi_after
   and (b) its shadow-calibrated form Lambda_before - Lambda_after (Lambda = online-LiRA
   log-likelihood ratio). This is a scoring analogue of their attack, not their trained
   attack classifier on shadow (original, unlearned) pairs.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .metrics import auc, tpr_at_fpr
from .models import per_example_loss

EPS = 1e-6


def phi(task, score, y):
    if task == "binary":
        p = np.clip(np.where(y == 1, score, 1 - score), EPS, 1 - EPS)
        return np.log(p) - np.log(1 - p)
    return -((score - y) ** 2)


def loss_attack(task, score_f, y_f, score_t, y_t):
    lf = per_example_loss(task, score_f, y_f)
    lt = per_example_loss(task, score_t, y_t)
    return {"mia_loss_auc": auc(-lf, -lt)}


class OfflineLiRA:
    def __init__(self, shadow_phi: np.ndarray, global_var: bool = False):
        """shadow_phi: (K, N) phi of N target records under K OUT shadow models."""
        self.mu = shadow_phi.mean(0)
        sd = shadow_phi.std(0, ddof=1) if shadow_phi.shape[0] > 1 else np.ones(shadow_phi.shape[1])
        if global_var:
            sd = np.full_like(sd, np.median(sd))
        self.sd = np.maximum(sd, 1e-3)

    def scores(self, phi_target, idx):
        return norm.cdf((phi_target - self.mu[idx]) / self.sd[idx])

    def attack(self, phi_f, idx_f, phi_t, idx_t):
        sf, st = self.scores(phi_f, idx_f), self.scores(phi_t, idx_t)
        return {"mia_lira_auc": auc(sf, st), "mia_lira_tpr05": tpr_at_fpr(sf, st, 0.05)}


def balanced_inclusion(n_shadows: int, n_targets: int, rng: np.random.Generator) -> np.ndarray:
    """(K, N) boolean matrix; each column has exactly K/2 True entries (K must be even)."""
    if n_shadows < 2 or n_shadows % 2:
        raise ValueError("n_shadows must be even and >= 2")
    base = np.zeros(n_shadows, bool)
    base[: n_shadows // 2] = True
    return np.stack([rng.permutation(base) for _ in range(n_targets)], axis=1)


class OnlineLiRA:
    SD_FLOOR = 1e-3

    def __init__(self, shadow_phi: np.ndarray, inclusion: np.ndarray):
        """shadow_phi: (K, N) phi of N targets under K shadows; inclusion: (K, N) bool, True = IN."""
        if shadow_phi.shape != inclusion.shape:
            raise ValueError("shape mismatch")
        inc = inclusion.astype(bool)
        n_in, n_out = inc.sum(0), (~inc).sum(0)
        if (n_in < 2).any() or (n_out < 2).any():
            raise ValueError("every target needs >= 2 IN and >= 2 OUT shadows")
        x_in = np.where(inc, shadow_phi, np.nan)
        x_out = np.where(~inc, shadow_phi, np.nan)
        self.mu_in, self.mu_out = np.nanmean(x_in, 0), np.nanmean(x_out, 0)
        self.sd_in = np.maximum(np.nanstd(x_in, 0, ddof=1), self.SD_FLOOR)
        self.sd_out = np.maximum(np.nanstd(x_out, 0, ddof=1), self.SD_FLOOR)
        self.n_in, self.n_out = n_in, n_out

    def scores(self, phi_target, idx):
        return (norm.logpdf(phi_target, self.mu_in[idx], self.sd_in[idx])
                - norm.logpdf(phi_target, self.mu_out[idx], self.sd_out[idx]))

    def offline(self, phi_target, idx):
        """Offline score from the OUT shadows only (about K/2 per target)."""
        return norm.cdf((phi_target - self.mu_out[idx]) / self.sd_out[idx])


def attack_metrics(sf, st, prefix):
    return {f"{prefix}_auc": auc(sf, st), f"{prefix}_tpr01": tpr_at_fpr(sf, st, 0.01),
            f"{prefix}_tpr001": tpr_at_fpr(sf, st, 0.001)}


def difference_attack(phi_before_f, phi_after_f, phi_before_t, phi_after_t,
                      lira: OnlineLiRA | None = None, idx_f=None, idx_t=None):
    """Members = deleted records (in the model before, not after); non-members = never trained on.
    Returns raw and (if `lira` is given) shadow-calibrated difference-attack metrics."""
    out = attack_metrics(phi_before_f - phi_after_f, phi_before_t - phi_after_t, "diff_raw")
    if lira is not None:
        cf = lira.scores(phi_before_f, idx_f) - lira.scores(phi_after_f, idx_f)
        ct = lira.scores(phi_before_t, idx_t) - lira.scores(phi_after_t, idx_t)
        out |= attack_metrics(cf, ct, "diff_cal")
    return out

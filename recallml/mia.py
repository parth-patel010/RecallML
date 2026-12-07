"""Membership-inference audits on the forget set.

Members = forget records (members of the ORIGINAL training set), non-members = test
records (never trained on). For a model retrained without the forget set both groups
are non-members, so its AUC is the "chance level" the unlearned model should match.

1. Loss-threshold attack (Yeom et al. 2018): score = -loss.
2. Offline LiRA (Carlini et al. 2022, offline variant): K shadow models trained on
   random halves of a shadow population that excludes every forget candidate and the
   test set (so all shadows are OUT for every target). Per-example Gaussian fit of the
   logit-scaled confidence under OUT; score = one-sided P(phi_OUT < phi_target).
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

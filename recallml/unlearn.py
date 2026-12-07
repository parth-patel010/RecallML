"""Unlearning methods. Each returns a new model; the original is never mutated.

Hyperparameters are fixed a priori (not tuned against the retrain reference) and
recorded in configs/main.json."""
from __future__ import annotations

import numpy as np
import torch

from .models import LinearModel, MLPModel, SISAEnsemble


# --------------------------------------------------------------------------- linear
def linear_newton(orig: LinearModel, XR, yR, XF, yF):
    """One Newton step from θ* towards the retain optimum (Guo et al. 2020's update,
    *without* the loss-perturbation noise, so no certificate is claimed). For ridge
    regression this is the exact sufficient-statistic downdate."""
    m = orig.clone()
    if m.task == "regression":
        XFa = m._aug(XF)
        m.A = orig.A - XFa.T @ XFa
        m.b = orig.b - XFa.T @ yF
        m.theta = np.linalg.solve(m.A, m.b)
        return m
    H = m.hessian(XR) + np.diag(m._reg(len(m.theta)))
    gF = m.grad_sum(XF, yF)
    m.theta = orig.theta + np.linalg.solve(H, gF)
    return m


def linear_warmstart(orig: LinearModel, XR, yR, XF=None, yF=None):
    """Re-optimise the (strictly convex) retain objective from θ*. Converges to the
    same unique minimiser as retraining, up to optimiser tolerance."""
    m = orig.clone()
    if m.task == "regression":
        return linear_newton(orig, XR, yR, XF, yF)
    return m.fit(XR, yR, init=orig.theta)


def linear_replace_warmstart(orig: LinearModel, XR, yR, XS, yS, XF=None, yF=None):
    """RecallSynth fast path for convex models: warm-start on R ∪ S (ridge: exact
    downdate of F and update with S)."""
    m = orig.clone()
    if m.task == "regression":
        XFa, XSa = m._aug(XF), m._aug(XS)
        m.A = orig.A - XFa.T @ XFa + XSa.T @ XSa
        m.b = orig.b - XFa.T @ yF + XSa.T @ yS
        m.theta = np.linalg.solve(m.A, m.b)
        return m
    return m.fit(np.vstack([XR, XS]), np.concatenate([yR, yS]), init=orig.theta)


# --------------------------------------------------------------------------- MLP helpers
def _t(a):
    return torch.tensor(a, dtype=torch.float32)


def _batches(n, bs, g):
    perm = torch.randperm(n, generator=g)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def mlp_finetune(orig: MLPModel, X, y, epochs=3, lr=1e-3, seed_offset=11):
    """Retain (or retain ∪ replacement) fine-tuning from the original weights."""
    m = orig.clone()
    m.lr = lr
    return m.fit(X, y, epochs=epochs, init_from=orig, seed_offset=seed_offset)


def mlp_gradient_ascent(orig: MLPModel, XF, yF, epochs=5, lr=1e-4, batch=64):
    m = orig.clone()
    opt = torch.optim.Adam(m.net.parameters(), lr=lr)
    Xf, yf = _t(XF), _t(yF)
    g = torch.Generator().manual_seed(int(m.seed) * 1000 + 21)
    for _ in range(epochs):
        for b in _batches(len(Xf), batch, g):
            opt.zero_grad()
            (-m.loss_fn(m.net(Xf[b]), yf[b])).backward()
            opt.step()
    return m


def mlp_gradient_difference(orig: MLPModel, XR, yR, XF, yF, epochs=3, lr=1e-3, alpha=0.1, batch=128):
    """NegGrad+ / gradient difference: descend on retain, ascend (weight alpha) on forget."""
    m = orig.clone()
    opt = torch.optim.Adam(m.net.parameters(), lr=lr)
    Xr, yr, Xf, yf = _t(XR), _t(yR), _t(XF), _t(yF)
    g = torch.Generator().manual_seed(int(m.seed) * 1000 + 31)
    for _ in range(epochs):
        for b in _batches(len(Xr), batch, g):
            fb = torch.randint(0, len(Xf), (min(batch, len(Xf)),), generator=g)
            opt.zero_grad()
            loss = m.loss_fn(m.net(Xr[b]), yr[b]) - alpha * m.loss_fn(m.net(Xf[fb]), yf[fb])
            loss.backward()
            opt.step()
    return m


def _divergence(task, s_out, t_out):
    if task == "binary":  # KL(teacher || student) between Bernoullis
        pt = torch.sigmoid(t_out).clamp(1e-6, 1 - 1e-6)
        ps = torch.sigmoid(s_out).clamp(1e-6, 1 - 1e-6)
        return (pt * (pt.log() - ps.log()) + (1 - pt) * ((1 - pt).log() - (1 - ps).log())).mean()
    return ((s_out - t_out) ** 2).mean()


def mlp_scrub(orig: MLPModel, XR, yR, XF, yF, epochs=3, max_epochs=1, lr=1e-3, gamma=1.0, batch=128):
    """SCRUB-style (Kurmanji et al. 2023) teacher-student unlearning: the student starts
    at the original model; max-steps push it away from the teacher on F, min-steps keep
    it close to the teacher (plus task loss) on R."""
    m = orig.clone()
    teacher = orig.net
    opt = torch.optim.Adam(m.net.parameters(), lr=lr)
    Xr, yr, Xf, yf = _t(XR), _t(yR), _t(XF), _t(yF)
    g = torch.Generator().manual_seed(int(m.seed) * 1000 + 41)
    for ep in range(epochs):
        if ep < max_epochs:
            for b in _batches(len(Xf), batch, g):
                with torch.no_grad():
                    t = teacher(Xf[b])
                opt.zero_grad()
                (-_divergence(m.task, m.net(Xf[b]), t)).backward()
                opt.step()
        for b in _batches(len(Xr), batch, g):
            with torch.no_grad():
                t = teacher(Xr[b])
            opt.zero_grad()
            out = m.net(Xr[b])
            (_divergence(m.task, out, t) + gamma * m.loss_fn(out, yr[b])).backward()
            opt.step()
    return m


# --------------------------------------------------------------------------- SISA
def sisa_unlearn(ens: SISAEnsemble, X_pool, y_pool, ids_pool, forget_ids, factory):
    """Retrain only the shards that contain forget records.
    Returns (model, n_retrained, per-shard retrain seconds)."""
    import time
    new = ens.clone()
    fset = set(forget_ids)
    affected = sorted({int(ens.shard_of[i]) for i in forget_ids})
    sh = np.array([ens.shard_of[i] for i in ids_pool])
    keep = np.array([i not in fset for i in ids_pool])
    secs = []
    for k in affected:
        msk = (sh == k) & keep
        t0 = time.perf_counter()
        new.models[k] = factory(k).fit(X_pool[msk], y_pool[msk])
        secs.append(time.perf_counter() - t0)
    return new, len(affected), secs

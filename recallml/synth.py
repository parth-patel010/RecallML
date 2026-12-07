"""RecallSynth: synthetic replacement generators, DP aggregates and privacy checks.

Hard rule enforced by the API: generators are fit on RETAIN data only. The forget
set is touched only through (optionally differentially private) low-dimensional
aggregates (per-class counts and clipped per-class feature sums), or -- in the
explicitly-labelled *leaky* ablation -- through its gradient sum.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, ndtri
from sklearn.neighbors import NearestNeighbors


def strata(y, task, edges=None):
    """Class labels for binary tasks; target-quantile bins (edges from retain) for regression."""
    if task == "binary":
        return y.astype(int), None
    if edges is None:
        edges = np.quantile(y, [0.25, 0.5, 0.75])
    return np.searchsorted(edges, y, side="right"), edges


class RandomGenerator:
    """Baseline: independent uniform features within retain ranges/levels, label from retain prior."""
    name = "random"

    def fit(self, frame: pd.DataFrame, y, task, numeric, categorical, rng):
        self.task, self.numeric, self.categorical = task, numeric, categorical
        self.lo = frame[numeric].min().to_numpy(float)
        self.hi = frame[numeric].max().to_numpy(float)
        self.levels = {c: np.array(sorted(frame[c].astype(str).unique())) for c in categorical}
        self.y_lo, self.y_hi = float(np.min(y)), float(np.max(y))
        self.prior = np.bincount(y.astype(int), minlength=2) / len(y) if task == "binary" else None
        return self

    def sample(self, n, rng, stratum=None):
        out = pd.DataFrame(rng.uniform(self.lo, self.hi, size=(n, len(self.numeric))), columns=self.numeric)
        for c in self.categorical:
            out[c] = rng.choice(self.levels[c], size=n)
        if self.task == "binary":
            y = rng.choice(2, size=n, p=self.prior) if stratum is None else np.full(n, stratum)
        else:
            y = rng.uniform(self.y_lo, self.y_hi, size=n)
        return out, y


class CopulaGenerator:
    """Distribution-preserving baseline: one Gaussian copula per stratum (class or
    target-quantile bin), with empirical marginals. Categorical columns are coded by
    frequency rank and inverted with the empirical CDF, so samples are valid levels."""
    name = "copula"

    def fit(self, frame: pd.DataFrame, y, task, numeric, categorical, rng):
        self.task, self.numeric, self.categorical = task, numeric, categorical
        self.cols = numeric + categorical + (["__y"] if task == "regression" else [])
        self.codes = {}
        for c in categorical:
            vc = frame[c].astype(str).value_counts()
            self.codes[c] = list(vc.index)
        st, self.edges = strata(y, task)
        self.n_strata = 2 if task == "binary" else 4
        self.prior = np.bincount(st, minlength=self.n_strata) / len(st)
        M = self._to_matrix(frame, y)
        self.per = {}
        for s in range(self.n_strata):
            Ms = M[st == s]
            if len(Ms) < 5:
                continue
            U = (pd.DataFrame(Ms).rank(method="average").to_numpy() - 0.5) / len(Ms)
            Zs = ndtri(U)
            C = np.corrcoef(Zs, rowvar=False)
            C = np.nan_to_num(C, nan=0.0)
            np.fill_diagonal(C, 1.0)
            C = 0.99 * C + 0.01 * np.eye(len(C))
            self.per[s] = (np.sort(Ms, axis=0), np.linalg.cholesky(C))
        return self

    def _to_matrix(self, frame, y):
        parts = [frame[self.numeric].to_numpy(float)]
        for c in self.categorical:
            m = {v: i for i, v in enumerate(self.codes[c])}
            parts.append(frame[c].astype(str).map(m).to_numpy(float)[:, None])
        if self.task == "regression":
            parts.append(np.asarray(y, float)[:, None])
        return np.hstack(parts)

    def sample(self, n, rng, stratum=None):
        if stratum is None:
            st = rng.choice(self.n_strata, size=n, p=self.prior)
        else:
            st = np.full(n, stratum)
        rows, labels = [], []
        for s in np.unique(st):
            k = int((st == s).sum())
            sorted_M, L = self.per[s]
            Z = rng.standard_normal((k, L.shape[0])) @ L.T
            U = ndtr(Z)
            idx = np.clip((U * len(sorted_M)).astype(int), 0, len(sorted_M) - 1)
            X = np.take_along_axis(sorted_M, idx, axis=0)
            # linear interpolation for numeric columns (avoid copying exact values)
            nn = len(self.numeric)
            idx2 = np.clip(idx + 1, 0, len(sorted_M) - 1)
            frac = U * len(sorted_M) - idx
            X2 = np.take_along_axis(sorted_M, idx2, axis=0)
            X[:, :nn] = X[:, :nn] + frac[:, :nn] * (X2[:, :nn] - X[:, :nn])
            if self.task == "regression":
                X[:, -1] = X[:, -1] + frac[:, -1] * (X2[:, -1] - X[:, -1])
            rows.append(X)
            labels.append(np.full(k, s))
        X = np.vstack(rows)
        lab = np.concatenate(labels)
        out = pd.DataFrame(X[:, :len(self.numeric)], columns=self.numeric)
        for j, c in enumerate(self.categorical):
            codes = X[:, len(self.numeric) + j].astype(int)
            out[c] = np.array(self.codes[c], dtype=object)[codes]
        y = lab if self.task == "binary" else X[:, -1]
        return out, y


# --------------------------------------------------------------------------- DP aggregates
def gaussian_sigma(sensitivity, eps, delta):
    return sensitivity * np.sqrt(2 * np.log(1.25 / delta)) / eps


def clip_rows(Phi, B):
    n = np.linalg.norm(Phi, axis=1, keepdims=True)
    return Phi * np.minimum(1.0, B / np.maximum(n, 1e-12))


def forget_aggregates(Phi_F, st_F, n_strata, B, eps=None, delta=1e-5, rng=None):
    """Per-stratum counts and clipped feature sums of the forget set.

    With eps=None the aggregates are exact (non-private ablation). Otherwise each of
    the two releases uses the Gaussian mechanism with (eps, delta) under replace-one
    adjacency (count sensitivity sqrt(2), sum sensitivity 2B), so the pair is
    (2 eps, 2 delta)-DP by basic composition."""
    Phi_F = clip_rows(Phi_F, B)
    counts = np.bincount(st_F, minlength=n_strata).astype(float)
    sums = np.stack([Phi_F[st_F == s].sum(0) for s in range(n_strata)])
    if eps is not None:
        counts = counts + rng.normal(0, gaussian_sigma(np.sqrt(2), eps, delta), counts.shape)
        sums = sums + rng.normal(0, gaussian_sigma(2 * B, eps, delta), sums.shape)
    return counts, sums


def allocate(counts, total):
    """Turn (noisy) counts into non-negative integers summing to the public total |F|."""
    c = np.maximum(counts, 0)
    if c.sum() <= 0:
        c = np.ones_like(c)
    raw = c / c.sum() * total
    out = np.floor(raw).astype(int)
    rem = total - out.sum()
    out[np.argsort(-(raw - out))[:rem]] += 1
    return out


def tilt_weights(Phi_pool, target, gamma=0.1):
    """Maximum-entropy (KL I-projection) reweighting of a candidate pool so that the
    weighted mean of Phi matches `target`: w ∝ exp(λᵀφ), λ = argmin logΣexp(Φλ) − λᵀt + γ/2|λ|²."""
    n, d = Phi_pool.shape

    def f(lam):
        a = Phi_pool @ lam
        lse = logsumexp(a)
        w = np.exp(a - lse)
        val = lse - np.log(n) - lam @ target + 0.5 * gamma * lam @ lam
        grad = Phi_pool.T @ w - target + gamma * lam
        return val, grad

    res = minimize(f, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    a = Phi_pool @ res.x
    w = np.exp(a - logsumexp(a))
    return w


def greedy_gradient_match(G_pool, g_target, k):
    """LEAKY ablation: greedily choose k pool rows whose gradient sum matches g_target."""
    chosen = np.zeros(len(G_pool), bool)
    r = g_target.copy()
    sq = (G_pool ** 2).sum(1)
    sel = []
    for _ in range(k):
        score = sq - 2 * G_pool @ r
        score[chosen] = np.inf
        j = int(np.argmin(score))
        chosen[j] = True
        sel.append(j)
        r = r - G_pool[j]
    return np.array(sel)


# --------------------------------------------------------------------------- privacy checks
def privacy_report(Z_S, Z_R, Z_F, Z_ref):
    """Distance-to-closest-record checks in the encoded space.

    closer_to_forget: fraction of rows whose nearest forget record is nearer than
    their nearest retain record. Compared against Z_ref, a held-out set of real
    non-member records from the same region (test records), which bounds what an
    F-independent sample would show."""
    nnR = NearestNeighbors(n_neighbors=1).fit(Z_R)
    nnF = NearestNeighbors(n_neighbors=1).fit(Z_F)

    def stats(Z):
        dR = nnR.kneighbors(Z)[0][:, 0]
        dF = nnF.kneighbors(Z)[0][:, 0]
        return dict(closer_to_forget=float(np.mean(dF < dR)), median_dcr_forget=float(np.median(dF)),
                    exact_forget_copies=int(np.sum(dF < 1e-6)))
    s, r = stats(Z_S), stats(Z_ref)
    return {"synth_" + k: v for k, v in s.items()} | {"heldout_" + k: v for k, v in r.items()}

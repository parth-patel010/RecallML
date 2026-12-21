"""RecallSynth: synthetic replacement generators, DP aggregates and privacy checks.

Hard rule enforced by the API: generators are fit on RETAIN data only. The forget
set is touched only through (optionally differentially private) low-dimensional
aggregates (per-class counts and clipped per-class feature sums), or -- in the
explicitly-labelled *leaky* ablation -- through its gradient sum.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtr, ndtri
from sklearn.neighbors import NearestNeighbors

from .preprocess import Encoder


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


def gaussian_exact_delta(sigma, sensitivity, eps):
    """Exact delta(eps) of the Gaussian mechanism (Balle & Wang 2018, analytic characterisation):
    N(0, sigma^2) noise on an l2-sensitivity-`sensitivity` query is (eps, delta)-DP iff
    delta >= Phi(D/(2s) - eps*s/D) - e^eps * Phi(-D/(2s) - eps*s/D).
    Used to check the classic calibration `gaussian_sigma`, whose textbook proof assumes eps < 1."""
    a, b = sensitivity / (2 * sigma), eps * sigma / sensitivity
    return float(ndtr(a - b) - np.exp(eps) * ndtr(-a - b))


def cmr_joint_mu(eps, delta):
    """Whitened L2 sensitivity of the JOINT release (counts, sums) under replace-one adjacency
    with |F| fixed: the pair is one Gaussian mechanism with covariance diag(sigma_c^2 I,
    sigma_S^2 I); after whitening, the worst case is a cross-stratum move,
    sqrt((sqrt2/sigma_c)^2 + (sqrt2*B/sigma_S)^2) = sqrt(3/2)/c (same stratum gives 1/c).
    Independent of B. Returns Delta/sigma of the equivalent single Gaussian mechanism."""
    c = np.sqrt(2 * np.log(1.25 / delta)) / eps
    return float(np.sqrt(1.5) / c)


def cmr_joint_delta(eps_total, eps, delta):
    """Exact delta(eps_total) of the joint release (Balle & Wang 2018, Thm 8)."""
    return gaussian_exact_delta(1.0 / cmr_joint_mu(eps, delta), 1.0, eps_total)


def cmr_joint_epsilon(eps, delta, target_delta=None):
    """Smallest eps_total with exact delta(eps_total) <= target_delta (default: delta) for
    the joint release, by bisection on the (monotone) Balle-Wang curve."""
    from scipy.optimize import brentq
    t = delta if target_delta is None else target_delta
    f = lambda e: np.log(max(cmr_joint_delta(e, eps, delta), 1e-300)) - np.log(t)
    if f(0.0) <= 0:
        return 0.0
    return float(brentq(f, 0.0, 10 * eps + 10, xtol=1e-12))


def clip_rows(Phi, B):
    """Per-record L2 clip to norm <= B (whole feature vector, incl. the standardised target
    for regression). A row with any non-finite entry is mapped to the zero vector, so the
    per-record norm bound -- and hence the sensitivity in Proposition 1 -- holds for every
    input, not only finite ones (no effect on the benchmark data, which is all finite)."""
    Phi = np.asarray(Phi, dtype=float)
    finite = np.isfinite(Phi).all(axis=1, keepdims=True)
    Phi = np.where(finite, Phi, 0.0)
    n = np.linalg.norm(Phi, axis=1, keepdims=True)
    return Phi * np.minimum(1.0, B / np.maximum(n, 1e-12))


def forget_aggregates(Phi_F, st_F, n_strata, B, eps=None, delta=1e-5, rng=None, sampler="ideal",
                      dg_rng=None, grid_bits=16):
    """Per-stratum counts and clipped feature sums of the forget set.

    With eps=None the aggregates are exact (non-private ablation). Otherwise each of
    the two releases uses the Gaussian mechanism with (eps, delta) under replace-one
    adjacency (count sensitivity sqrt(2), sum sensitivity 2B), so the pair is
    (2 eps, 2 delta)-DP by basic composition (and, analysed jointly as one Gaussian
    mechanism, (cmr_joint_epsilon(eps, delta), delta)-DP; see Proposition 1).

    The record universe is: stratum index in {0, ..., n_strata-1} (binary labels in {0,1};
    regression strata come from `strata` with retain-only edges and are always in range).
    A stratum outside that range is rejected before any noise is drawn: such a record is
    outside the domain the guarantee is stated for, and silently growing the count vector
    (np.bincount would) would change the release dimension and break the sensitivity bound.

    sampler="ideal" (default; used by the benchmark) adds numpy floating-point Gaussian noise:
    the guarantee then assumes an ideal sampler and exact arithmetic (review-packet G-FP1/2).
    sampler="discrete" is the hardened path (`_forget_aggregates_discrete`): integer
    aggregates on a public grid and exact discrete Gaussian noise from secret entropy."""
    st_F = np.asarray(st_F)
    if st_F.size and (st_F.min() < 0 or st_F.max() >= n_strata):
        raise ValueError("forget_aggregates: stratum index outside {0..n_strata-1}; "
                         "binary labels must be 0/1 (record outside the DP domain)")
    if sampler == "discrete" and eps is not None:
        return _forget_aggregates_discrete(Phi_F, st_F, n_strata, B, eps, delta, dg_rng, grid_bits)
    if sampler not in ("ideal", "discrete"):
        raise ValueError("sampler must be 'ideal' or 'discrete'")
    Phi_F = clip_rows(Phi_F, B)
    counts = np.bincount(st_F, minlength=n_strata).astype(float)
    sums = np.stack([Phi_F[st_F == s].sum(0) for s in range(n_strata)])
    if eps is not None:
        counts = counts + rng.normal(0, gaussian_sigma(np.sqrt(2), eps, delta), counts.shape)
        sums = sums + rng.normal(0, gaussian_sigma(2 * B, eps, delta), sums.shape)
    return counts, sums


MAX_GRID_BITS = 24


def _clip_rows_safe(Phi, B):
    """Overflow-free per-record L2 clip used by the hardened path (same map as `clip_rows` in
    exact arithmetic). Each finite row is scaled by its max-abs entry first, so no square
    overflows or underflows and no floating-point warning can be raised by any input value
    (warnings would be a data-dependent side output). Non-finite rows -> zero vector."""
    Phi = np.array(Phi, dtype=float, copy=True)
    if Phi.ndim != 2:
        raise ValueError("feature matrix must be 2-D")
    with np.errstate(all="ignore"):
        finite = np.isfinite(Phi).all(axis=1)
        Phi[~finite] = 0.0
        a = np.abs(Phi).max(axis=1) if Phi.shape[1] else np.zeros(len(Phi))
        nz = a > 0
        Xs = np.zeros_like(Phi)
        Xs[nz] = Phi[nz] / a[nz, None]                   # entries in [-1, 1], max-abs entry = +-1
        ns = np.linalg.norm(Xs, axis=1)                  # in [1, sqrt(d)] for non-zero rows
        scale = np.zeros(len(Phi))
        scale[nz] = np.minimum(a[nz], B / ns[nz])        # ||row|| = a * ns; clip factor applied to Xs
        keep = nz & (a <= B / np.where(nz, ns, 1.0))     # within the ball: return the row unchanged
        U = Xs * scale[:, None]
        U[keep] = Phi[keep]
        return U


def integer_rows(Phi, B, grid_bits=16, return_stats=False):
    """Hardened per-record map for the discrete path: clip to norm B (overflow-free), snap every
    coordinate to the public grid gamma = B / 2^grid_bits (round half to even, `np.rint`), and zero
    any row whose EXACT integer squared norm exceeds M^2, M = floor(2^grid_bits + sqrt(d)/2) + 1.

    Returns the int64 rows, gamma and M (and, with return_stats, the number of rows zeroed by the
    integer norm check). After this map every record satisfies ||v||_2 <= M, checked in exact
    integer arithmetic, so it does not rely on any floating-point error analysis: integer sums
    have replace-one sensitivity <= 2M (same stratum) and <= sqrt2 M (cross stratum).

    By the triangle inequality ||v|| <= ||u||/gamma + sqrt(d)/2 <= 2^grid_bits (1 + O(d ulp)) +
    sqrt(d)/2 < M, so for any input the norm check is a safety net that should never fire
    (tested on adversarial rows: ties, negatives, rows at norm exactly B, extreme magnitudes).

    Public-parameter checks (raised before any noise is drawn; none depends on F's contents):
    B positive, finite and with gamma a normal float; 1 <= grid_bits <= 24; no int64 overflow in
    the squared norms (d (2^grid_bits + 2)^2 < 2^62)."""
    if not (isinstance(grid_bits, (int, np.integer)) and 1 <= grid_bits <= MAX_GRID_BITS):
        raise ValueError(f"grid_bits must be an integer in [1, {MAX_GRID_BITS}]")
    grid_bits = int(grid_bits)
    if not (np.isfinite(B) and B > 0):
        raise ValueError("clip bound B must be positive and finite")
    gamma = float(B) / 2 ** grid_bits
    if not (np.isfinite(gamma) and gamma >= np.finfo(float).tiny):
        raise ValueError("grid step B / 2^grid_bits underflows; B is too small")
    U = _clip_rows_safe(Phi, float(B))
    d = U.shape[1]
    lim = 2 ** grid_bits + 1                             # |u_j| / gamma <= 2^grid_bits (1 + O(ulp))
    if d * (lim + 1) ** 2 >= 2 ** 62:
        raise ValueError("feature dimension too large for exact int64 norms at this grid")
    with np.errstate(all="ignore"):
        W = np.rint(U / gamma)
    W = np.clip(np.nan_to_num(W, nan=0.0), -lim, lim)    # defensive: never active for finite U
    V = W.astype(np.int64)
    M = int(math.floor(2 ** grid_bits + math.sqrt(d) / 2)) + 1
    sq = (V * V).sum(1)                                  # exact: d (2^b + 2)^2 < 2^62
    bad = sq > M * M
    V[bad] = 0
    return (V, gamma, M, int(bad.sum())) if return_stats else (V, gamma, M)


def integer_query(Phi_F, st_F, n_strata, B, grid_bits=16):
    """The exact integer query of the hardened path, BEFORE noise: per-stratum counts and
    per-stratum sums of `integer_rows`, both int64, computed with integer arithmetic only.
    Returns (counts, sums, gamma, M)."""
    st_F = np.asarray(st_F)
    Phi_F = np.asarray(Phi_F, dtype=float)
    if Phi_F.ndim != 2 or len(Phi_F) != len(st_F):
        raise ValueError("Phi_F must be 2-D with one row per stratum label")
    if st_F.size and not np.issubdtype(st_F.dtype, np.integer):
        raise ValueError("stratum labels must be integers")
    if st_F.size and (st_F.min() < 0 or st_F.max() >= n_strata):
        # defence in depth (forget_aggregates checks too): bincount would silently grow the
        # count vector and np.add.at would raise mid-way; both change the release's shape
        raise ValueError("stratum index outside {0..n_strata-1}")
    V, gamma, M = integer_rows(Phi_F, B, grid_bits)
    if len(V) * (2 ** grid_bits + 1) >= 2 ** 62:
        raise ValueError("forget set too large for exact int64 sums at this grid")
    st_F = st_F.astype(np.int64)
    counts = np.bincount(st_F, minlength=n_strata).astype(np.int64)
    sums = np.zeros((n_strata, V.shape[1]), dtype=np.int64)
    np.add.at(sums, st_F, V)                             # fixed-shape scatter-add, integers only
    return counts, sums, gamma, M


def discrete_variances(eps, delta, M):
    """Certified rational variances of the hardened path: sigma_c^2 >= 2 c^2 (counts) and
    sigma_S^2 >= (2 M c)^2 (integer sums), c = c_{eps,delta} as a REAL number (dgauss.calibrated_variance)."""
    from . import dgauss as DG
    return DG.calibrated_variance(2, eps, delta), DG.calibrated_variance(4 * M * M, eps, delta)


def _forget_aggregates_discrete(Phi_F, st_F, n_strata, B, eps, delta, dg_rng=None, grid_bits=16):
    """Hardened CMR releases (Canonne, Kamath & Steinke 2020/2022). Counts are integers with
    replace-one L2 sensitivity sqrt2; integer sums of `integer_rows` have sensitivity 2M
    (cross-stratum: sqrt2 M). Noise: independent discrete Gaussians with CERTIFIED rational
    variances sigma_c^2 >= 2 c^2 and sigma_S^2 >= (2 M c)^2 (`discrete_variances`). So the weighted
    sensitivity sum_j (q_j - q'_j)^2 / sigma_j^2 is <= 3/(2 c^2) and the pair is (3/(4 c^2))-zCDP
    by CKS Thm 14 (multivariate discrete Gaussian, independent coordinates). Floats re-enter only
    after the noise is added (post-processing): counts as float, sums times gamma.
    Default randomness: OS CSPRNG (secrets.SystemRandom)."""
    from . import dgauss as DG
    counts, sums, gamma, M = integer_query(Phi_F, st_F, n_strata, B, grid_bits)
    s2c, s2s = discrete_variances(eps, delta, M)
    counts = counts + DG.discrete_gaussian_vector(s2c, counts.shape, dg_rng)
    sums = sums + DG.discrete_gaussian_vector(s2s, sums.shape, dg_rng)
    return counts.astype(float), sums.astype(float) * gamma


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


def tilt_weights(Phi_pool, target, gamma=0.1, tilt_strength=1.0):
    """Maximum-entropy (KL I-projection) reweighting of a candidate pool so that the
    weighted mean of Phi matches `target`: w ∝ exp(α λᵀφ), λ = argmin logΣexp(Φλ) − λᵀt + γ/2|λ|².
    tilt_strength (α >= 0, default 1.0) scales the exponential tilt; α = 0 yields exact uniform
    weights 1/n (untilted copula sampling within the stratum)."""
    if tilt_strength < 0:
        raise ValueError("tilt_strength must be >= 0")
    n, d = Phi_pool.shape
    if tilt_strength == 0.0:
        return np.full(n, 1.0 / n, dtype=float)

    def f(lam):
        a = Phi_pool @ lam
        lse = logsumexp(a)
        w = np.exp(a - lse)
        val = lse - np.log(n) - lam @ target + 0.5 * gamma * lam @ lam
        grad = Phi_pool.T @ w - target + gamma * lam
        return val, grad

    res = minimize(f, np.zeros(d), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    a = float(tilt_strength) * (Phi_pool @ res.x)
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


# --------------------------------------------------------------------------- CMR formal path
def phi_matrix(task, Z, y, yr_mu, yr_sd):
    """CMR feature map: encoded features, plus the (retain-)standardised target for regression."""
    return np.hstack([Z, ((np.asarray(y, float) - yr_mu) / yr_sd)[:, None]]) if task == "regression" else Z


class CMRArtifacts:
    """Every preprocessing artefact CMR's formal path uses, fit on the RETAIN set only.

    encoder (one-hot levels, standardisation), target standardisation (regression),
    stratification edges, per-stratum copula marginals/correlations, and the clipping
    bound B. None of these may depend on the forget set F; Proposition 1 relies on it,
    and tests/test_cmr_independence.py checks it byte-for-byte."""

    def __init__(self, frame_R, y_R, task, numeric, categorical, clip_quantile, rng=None):
        y_R = np.asarray(y_R, float)
        self.task, self.numeric, self.categorical = task, list(numeric), list(categorical)
        self.encoder = Encoder(numeric, categorical).fit(frame_R)
        self.copula = CopulaGenerator().fit(frame_R, y_R, task, list(numeric), list(categorical), rng)
        self.yr_mu, self.yr_sd = float(y_R.mean()), float(y_R.std() + 1e-8)
        PhiR = phi_matrix(task, self.encoder.transform(frame_R), y_R, self.yr_mu, self.yr_sd)
        self.B = float(np.quantile(np.linalg.norm(PhiR, axis=1), clip_quantile))

    def phi(self, frame, y):
        return phi_matrix(self.task, self.encoder.transform(frame), y, self.yr_mu, self.yr_sd)

    def digest(self) -> str:
        """SHA-256 over a canonical serialisation of all artefacts (for the independence test)."""
        import hashlib
        h = hashlib.sha256()

        def add(x):
            h.update(np.ascontiguousarray(np.asarray(x, dtype=float)).tobytes())

        e, c = self.encoder, self.copula
        add(e.mu); add(e.sd)
        for k in e.categorical:
            h.update(("|".join(e.levels[k]) + "#").encode())
        for k in c.categorical:
            h.update(("|".join(c.codes[k]) + "#").encode())
        add(c.prior)
        if c.edges is not None:
            add(c.edges)
        for s in sorted(c.per):
            add(c.per[s][0]); add(c.per[s][1])
        add([self.yr_mu, self.yr_sd, self.B])
        return h.hexdigest()


def cmr_replacement(art: CMRArtifacts, frame_F, y_F, n_f, eps, delta, pool_factor, gamma, rng,
                    sampler="ideal", dg_rng=None, tilt_strength=1.0, use_forget_counts=True):
    """RecallSynth-CMR (Algorithm 1). The forget set (frame_F, y_F) is read ONLY by
    `forget_aggregates`; everything else is a function of the retain-only artefacts,
    the public size n_f, the noisy releases and independent randomness.
    Returns the replacement records in RAW feature space: (frame_S, y_S).

    Ablation controls (defaults match Algorithm 1 identically):
      tilt_strength: exponential tilt multiplier α >= 0 (0.0 = uniform within-stratum weights).
      use_forget_counts: if True (default), allocate strata from DP forget counts; if False,
        allocate strata from the retain-only copula prior (with tilt_strength=0.0, this recovers
        exact untilted retain-only copula replacement without touching F)."""
    if tilt_strength < 0:
        raise ValueError("tilt_strength must be >= 0")
    cop, B = art.copula, art.B
    if not use_forget_counts and tilt_strength == 0.0:
        # Pure retain-only copula (F is not read at all)
        f_s, y_s = cop.sample(n_f, rng)
        return f_s.reset_index(drop=True), np.asarray(y_s, float)
    if len(frame_F) != len(y_F) or len(y_F) != n_f:
        raise ValueError("cmr_replacement: |frame_F|, |y_F| and the public n_f must agree")
    with np.errstate(all="ignore"):                   # no data-dependent floating-point warnings
        yF = np.asarray(y_F, float)
        if sampler == "discrete" and art.task == "binary" and yF.size and not np.isin(yF, (0.0, 1.0)).all():
            # hardened path: the record universe is exactly y in {0,1}; reject (before any noise)
            # instead of truncating e.g. 0.7 -> 0 or -0.5 -> 0 as astype(int) does
            raise ValueError("cmr_replacement: binary labels must be exactly 0 or 1")
        stF, _ = strata(yF, art.task, cop.edges)
        PhiF = art.phi(frame_F, y_F)
        counts, sums = forget_aggregates(PhiF, stF, cop.n_strata, B, eps, delta, rng, sampler=sampler, dg_rng=dg_rng)
    del PhiF, stF, yF                                 # F is not used below this line
    alloc = allocate(counts if use_forget_counts else cop.prior, n_f)
    kappa = 0.0 if eps is None else gaussian_sigma(2 * B, eps, delta) / B
    frames, ys = [], []
    for s in range(cop.n_strata):
        k = int(alloc[s])
        if k == 0 or s not in cop.per:
            continue
        m = max(500, pool_factor * k)
        f_p, y_p = cop.sample(m, rng, stratum=s)
        y_p = np.asarray(y_p, float)
        if tilt_strength == 0.0:
            w = np.full(m, 1.0 / m, dtype=float)
        else:
            Phip = clip_rows(art.phi(f_p, y_p), B)
            target = (sums[s] + kappa * Phip.mean(0)) / (max(counts[s], 0.0) + kappa + 1e-12)
            w = tilt_weights(Phip, target, gamma, tilt_strength=tilt_strength)
        pick = rng.choice(m, size=k, replace=False, p=w)
        frames.append(f_p.iloc[pick].reset_index(drop=True))
        ys.append(y_p[pick])
    return pd.concat(frames, ignore_index=True), np.concatenate(ys)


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

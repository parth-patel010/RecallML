"""Exact discrete Gaussian sampling (Canonne, Kamath & Steinke, "The Discrete Gaussian for
Differential Privacy", NeurIPS 2020 / JPC 2022, Algorithms 1-3).

Every step uses integer or rational (fractions.Fraction) arithmetic only, and the only source of
randomness is `rng.randrange(n)`, an exact uniform integer draw. With the default source
(`secrets.SystemRandom`, the OS CSPRNG) the samples come from secret entropy. Passing a
seeded `random.Random` is for tests and reproducible evaluation only; seeded output is NOT a
private release.

This closes the "ideal sampler" gap (Mironov, CCS 2012) for the hardened CMR path; it does not
make the rest of the pipeline constant-time (timing side channels are out of scope)."""
from __future__ import annotations

import math
import secrets
from fractions import Fraction

_SYS = secrets.SystemRandom()


def _bern(p: Fraction, rng) -> bool:
    """Bernoulli(p) for rational p in [0, 1], exactly."""
    if p <= 0:
        return False
    if p >= 1:
        return True
    return rng.randrange(p.denominator) < p.numerator


def bernoulli_exp(gamma, rng=None) -> bool:
    """Bernoulli(exp(-gamma)) for rational gamma >= 0 (CKS Algorithm 1, von Neumann)."""
    rng = rng or _SYS
    gamma = Fraction(gamma)
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if gamma <= 1:
        k = 1
        while _bern(gamma / k, rng):
            k += 1
        return k % 2 == 1
    for _ in range(math.floor(gamma)):
        if not bernoulli_exp(Fraction(1), rng):
            return False
    return bernoulli_exp(gamma - math.floor(gamma), rng)


def discrete_laplace(t: int, rng=None) -> int:
    """Sample P[X=x] proportional to exp(-|x|/t) on the integers, t a positive integer (CKS Algorithm 2)."""
    rng = rng or _SYS
    if t < 1 or int(t) != t:
        raise ValueError("t must be a positive integer")
    t = int(t)
    while True:
        u = rng.randrange(t)
        if not bernoulli_exp(Fraction(u, t), rng):
            continue
        v = 0
        while bernoulli_exp(Fraction(1), rng):
            v += 1
        x = u + t * v
        neg = rng.randrange(2) == 1
        if neg and x == 0:
            continue
        return -x if neg else x


def discrete_gaussian(sigma2, rng=None) -> int:
    """Sample N_Z(0, sigma2): P[X=x] proportional to exp(-x^2/(2 sigma2)), rational sigma2 > 0 (CKS Algorithm 3)."""
    rng = rng or _SYS
    s2 = Fraction(sigma2)
    if s2 <= 0:
        raise ValueError("sigma2 must be > 0")
    t = math.isqrt(s2.numerator // s2.denominator) + 1          # floor(sigma) + 1
    while True:
        y = discrete_laplace(t, rng)
        g = (abs(y) - s2 / t) ** 2 / (2 * s2)
        if bernoulli_exp(g, rng):
            return y


def rational_upper(x: float, bits: int = 30) -> Fraction:
    """A rational >= x (for x >= 0), within 2^-bits relative-ish slack: used so that the
    sampled variance is never below the calibrated one (rounding up only adds privacy)."""
    if not (x > 0 and math.isfinite(x)):
        raise ValueError("variance must be positive and finite")
    return Fraction(math.ceil(x * 2 ** bits) + 1, 2 ** bits)


def discrete_gaussian_vector(sigma2, shape, rng=None):
    """Array of independent N_Z(0, sigma2) samples (Python ints in an int64 array)."""
    import numpy as np
    n = int(np.prod(shape)) if len(shape) else 1
    out = np.fromiter((discrete_gaussian(sigma2, rng) for _ in range(n)), dtype=np.int64, count=n)
    return out.reshape(shape)

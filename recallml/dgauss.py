"""Exact discrete Gaussian sampling (Canonne, Kamath & Steinke, "The Discrete Gaussian for
Differential Privacy", NeurIPS 2020 / JPC 2022, Algorithms 1-3).

Every step uses integer or rational (fractions.Fraction) arithmetic only, and the only source of
randomness is `rng.randrange(n)`, an exact uniform integer draw. With the default source
(`secrets.SystemRandom`, the OS CSPRNG) the samples come from secret entropy. Passing a
seeded `random.Random` is for tests and reproducible evaluation only; seeded output is NOT a
private release.

This closes the "ideal sampler" gap (Mironov, CCS 2012) for the hardened CMR path. It is NOT
constant-time: the number of rejected rounds reveals only rejected candidates (CKS, Sec. 5,
footnote 13), but the work done in the ACCEPTED round (the geometric loop in `discrete_laplace`,
the floor(gamma) loop in `bernoulli_exp`, and big-integer sizes) grows with |output|. An adversary
who can time individual draws therefore learns something about |noise|, and so about the true
query value; Jin, McMurtry, Rubinstein & Ohrimenko (IEEE S&P 2022) demonstrated exactly such a
timing attack on CKS's reference implementation. Timing adversaries are outside the threat model
(review packet G-T1).

Theorem numbers in this repository's code comments follow arXiv:2004.00010v6 (Thm 4, Cor 13,
Thm 14). The paper cites the journal version (JPC 2022), where these are Thm 2.3, Cor 2.12 and
Thm 2.13; Algorithms 1-3 and Sec. 5.4 have the same numbers in both (checked 16 Dec 2026)."""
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
    """A rational >= the float x (x > 0), with absolute slack <= 2^(1-bits).

    Caveat (audit 15 Dec 2026): this is an upper bound on the FLOAT x only. If x is itself a
    rounded float computation of a real-valued variance (e.g. (2 M c)^2 with c from math.log /
    math.sqrt), the float can be below the real value by more than 2^-bits once x > ~2^22, so
    this function alone does NOT certify "variance >= calibrated variance". Use
    `calibrated_variance` for that."""
    if not (x > 0 and math.isfinite(x)):
        raise ValueError("variance must be positive and finite")
    return Fraction(math.ceil(x * 2 ** bits) + 1, 2 ** bits)


# relative margin that dominates the float error of math.log(1.25 / delta) (a few ulp, ~1e-15)
_LOG_MARGIN = Fraction(1, 2 ** 40)


def calibrated_variance(k, eps, delta, bits: int = 30) -> Fraction:
    """Certified rational upper bound on the real number  k * c^2,  c^2 = 2 ln(1.25/delta) / eps^2,
    where eps, delta are the exact values of the given floats and k >= 0 is an int or Fraction
    (k = 2 for the count release, k = 4 M^2 for the integer-sum release).

    Only ln(1.25/delta) is transcendental. It is evaluated in float64 (relative error a few ulp,
    since 1.25/delta >= 1.25 makes ln >= 0.22) and inflated by the relative margin 2^-40 >> that
    error; every other operation is exact rational arithmetic, and the result is rounded UP to a
    multiple of 2^-bits. So the returned variance is >= the calibrated real variance, which is what
    the zCDP accounting (rho = 3/(4 c^2)) assumes."""
    if not (isinstance(eps, (int, float, Fraction)) and math.isfinite(eps) and eps > 0):
        raise ValueError("eps must be positive and finite")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0, 1)")
    k = Fraction(k)
    if k <= 0:
        raise ValueError("k must be > 0")
    ln_up = Fraction(math.log(1.25 / float(delta))) * (1 + _LOG_MARGIN)
    v = k * 2 * ln_up / Fraction(eps) ** 2
    q = 2 ** bits
    return Fraction(-((-v.numerator * q) // v.denominator), q)          # ceil(v * q) / q


def discrete_gaussian_vector(sigma2, shape, rng=None):
    """Array of independent N_Z(0, sigma2) samples (Python ints in an int64 array)."""
    import numpy as np
    n = int(np.prod(shape)) if len(shape) else 1
    out = np.fromiter((discrete_gaussian(sigma2, rng) for _ in range(n)), dtype=np.int64, count=n)
    return out.reshape(shape)

"""Privacy accounting across repeated deletion requests, and a per-individual budget ledger.

Why this exists. Proposition 1 is a statement about ONE deletion request. A record that is read
by several CMR releases (the same person re-submitted, a retry after a failure, overlapping cohort
requests processed against the same snapshot, duplicate rows of one person) accumulates privacy
loss. This module

* converts one CMR request into zero-concentrated DP (zCDP, Bun & Steinke, TCC 2016): the joint
  (counts, sums) release is one Gaussian mechanism with whitened sensitivity mu = sqrt(3/2)/c, so
  it is rho = mu^2 / 2 zCDP; the same holds for the hardened discrete-Gaussian path (Canonne,
  Kamath & Steinke 2020, Thm 14);
* composes k requests four ways: basic composition of the per-request (2 eps, 2 delta) bound,
  advanced composition (Dwork, Rothblum & Vadhan, FOCS 2010, Thm III.3), zCDP (additive in rho;
  converted with Bun-Steinke Prop 1.3 or the tighter Canonne-Kamath-Steinke Cor 13), and the exact
  Gaussian-DP curve (Dong, Roth & Su, JRSSB 2022: k Gaussian mechanisms with mu_i compose to one
  with sqrt(sum mu_i^2); exact only for the ideal continuous sampler);
* implements `PrivacyLedger`, which charges every subject BEFORE any noise is drawn and
  refuses (routes to full retraining) or flags a request that would exceed a lifetime budget.

The guarantee is stated in the paper (Corollary "lifetime") and in review-packet/statement.md."""
from __future__ import annotations

import json
import math
import os
import tempfile
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr


# --------------------------------------------------------------------------- per-request cost
def calib_c(eps, delta):
    """c_{eps,delta} = sqrt(2 ln(1.25/delta)) / eps (sigma = Delta * c)."""
    return math.sqrt(2 * math.log(1.25 / delta)) / eps


def cmr_request_mu(eps, delta):
    """Gaussian-DP parameter of one CMR request (both releases jointly, worst case cross-stratum)."""
    return math.sqrt(1.5) / calib_c(eps, delta)


def cmr_request_rho(eps, delta, group_size=1):
    """zCDP cost of one CMR request for a subject with `group_size` records in F
    (replacing m records moves the query by at most m times the one-record sensitivity, by the
    triangle inequality, so mu scales by m and rho by m^2)."""
    return 0.5 * (group_size * cmr_request_mu(eps, delta)) ** 2


# --------------------------------------------------------------------------- conversions
def gdp_delta(mu, eps):
    """Exact delta(eps) of a mu-GDP mechanism (Dong, Roth & Su 2022, Cor 2.13; = Balle & Wang Thm 8)."""
    if mu <= 0:
        return 0.0
    return float(ndtr(-eps / mu + mu / 2) - math.exp(eps) * ndtr(-eps / mu - mu / 2))


def gdp_epsilon(mu, delta):
    """Smallest eps >= 0 with gdp_delta(mu, eps) <= delta."""
    if gdp_delta(mu, 0.0) <= delta:
        return 0.0
    f = lambda e: math.log(max(gdp_delta(mu, e), 1e-300)) - math.log(delta)
    hi = 1.0
    while f(hi) > 0:
        hi *= 2
    return float(brentq(f, 0.0, hi, xtol=1e-12))


def zcdp_epsilon_bs(rho, delta):
    """Bun & Steinke 2016, Prop 1.3: rho-zCDP => (rho + 2 sqrt(rho ln(1/delta)), delta)-DP."""
    return rho + 2 * math.sqrt(rho * math.log(1 / delta))


def zcdp_delta_cks(rho, eps):
    """Canonne, Kamath & Steinke 2020, Cor 13:
    delta = inf_{alpha>1} exp((alpha-1)(alpha rho - eps)) / (alpha-1) * (1 - 1/alpha)^alpha."""
    if rho <= 0:
        return 0.0

    def logd(la):                                   # alpha = 1 + exp(la)
        a = 1.0 + math.exp(la)
        return (a - 1) * (a * rho - eps) - math.log(a - 1) + a * math.log1p(-1 / a)

    r = minimize_scalar(logd, bounds=(-30, 30), method="bounded", options={"xatol": 1e-10})
    return float(min(1.0, math.exp(min(r.fun, 0.0))))


def zcdp_epsilon_cks(rho, delta):
    """Smallest eps with zcdp_delta_cks(rho, eps) <= delta."""
    if rho <= 0:
        return 0.0
    f = lambda e: math.log(max(zcdp_delta_cks(rho, e), 1e-300)) - math.log(delta)
    if f(0.0) <= 0:
        return 0.0
    hi = max(1.0, zcdp_epsilon_bs(rho, delta))
    while f(hi) > 0:
        hi *= 2
    return float(brentq(f, 0.0, hi, xtol=1e-10))


def rho_for_target(eps, delta):
    """Largest rho whose CKS conversion gives (eps, delta)-DP: the lifetime zCDP budget."""
    f = lambda r: zcdp_epsilon_cks(r, delta) - eps
    lo, hi = 1e-12, 1.0
    while f(hi) < 0:
        hi *= 2
    return float(brentq(f, lo, hi, xtol=1e-14, rtol=1e-12))


# --------------------------------------------------------------------------- composition
def advanced_composition(k, eps, delta, delta_prime):
    """Dwork, Rothblum & Vadhan 2010, Thm III.3: k-fold adaptive composition of (eps, delta)-DP
    mechanisms is (sqrt(2k ln(1/delta')) eps + k eps (e^eps - 1), k delta + delta')-DP."""
    return (math.sqrt(2 * k * math.log(1 / delta_prime)) * eps + k * eps * math.expm1(eps),
            k * delta + delta_prime)


def lifetime_epsilons(k, eps, delta, target_delta):
    """Lifetime (eps, delta) after k CMR requests that each read the same record, per accountant.
    Returns a dict; 'basic' and 'advanced' carry their own (larger) delta."""
    per_eps, per_delta = 2 * eps, 2 * delta            # Proposition 1, one request
    adv_e, adv_d = advanced_composition(k, per_eps, per_delta, target_delta)
    rho = k * cmr_request_rho(eps, delta)
    return {
        "basic_eps": k * per_eps, "basic_delta": k * per_delta,
        "advanced_eps": adv_e, "advanced_delta": adv_d,
        "zcdp_bs_eps": zcdp_epsilon_bs(rho, target_delta),
        "zcdp_cks_eps": zcdp_epsilon_cks(rho, target_delta),
        "gdp_exact_eps": gdp_epsilon(math.sqrt(k) * cmr_request_mu(eps, delta), target_delta),
        "rho": rho,
    }


def max_requests(eps_life, delta_life, eps, delta, group_size=1):
    """How many CMR requests may read one subject's record(s) under a lifetime (eps, delta) budget,
    with the ledger's (zCDP + CKS) accounting. 0 if not even one fits."""
    return int(math.floor(rho_for_target(eps_life, delta_life) / cmr_request_rho(eps, delta, group_size) + 1e-12))


# --------------------------------------------------------------------------- ledger
@dataclass
class LedgerDecision:
    request_id: str
    allowed: bool                 # CMR path may run (noise may be drawn)
    route: str                    # "cmr" or "retrain" (refused requests are served by exact retraining)
    flagged: bool                 # charged although over budget (policy "flag")
    over_budget: list = field(default_factory=list)    # subjects that would exceed / exceed the budget
    charged: dict = field(default_factory=dict)        # subject -> rho charged by this request


class PrivacyLedger:
    """Lifetime zCDP budget ledger for CMR releases.

    scope="individual": one account per subject id; a request charges each subject in F
        m^2 * rho_request, where m is the number of that subject's records in F.
    scope="dataset": one shared account; every request charges group_size^2 * rho_request.
        Use this when records cannot be linked to people (it bounds everyone at once).
    policy="refuse": a request that would push any account over budget is NOT charged and is
        routed to full retraining on R (exact unlearning; it draws no noise and releases nothing
        about F beyond what retraining reveals). policy="flag": it is charged, runs, and is flagged.

    Charging happens before any noise is drawn and is never refunded: a failed or retried
    request has already consumed budget, because fresh noise on the same records composes.
    State is a JSON file written atomically (write temp file, fsync, os.replace)."""

    def __init__(self, rho_budget, scope="individual", policy="refuse", group_size=1, path=None):
        if scope not in ("individual", "dataset"):
            raise ValueError("scope must be 'individual' or 'dataset'")
        if policy not in ("refuse", "flag"):
            raise ValueError("policy must be 'refuse' or 'flag'")
        if not rho_budget > 0:
            raise ValueError("rho_budget must be > 0")
        self.rho_budget, self.scope, self.policy = float(rho_budget), scope, policy
        self.group_size, self.path = int(group_size), path
        self.spent_rho: dict[str, float] = {}
        self.events: list[dict] = []

    @classmethod
    def from_target(cls, eps_life, delta_life, **kw):
        led = cls(rho_for_target(eps_life, delta_life), **kw)
        led.target = (eps_life, delta_life)
        return led

    # -- queries
    def spent(self, subject) -> float:
        key = "*" if self.scope == "dataset" else str(subject)
        return self.spent_rho.get(key, 0.0)

    def epsilon(self, subject, delta) -> float:
        """Current lifetime epsilon of a subject at delta (CKS conversion of spent rho)."""
        return zcdp_epsilon_cks(self.spent(subject), delta)

    def _charges(self, subject_ids, rho_request):
        if self.scope == "dataset":
            return {"*": (self.group_size ** 2) * rho_request}
        return {str(s): (m ** 2) * rho_request for s, m in Counter(map(str, subject_ids)).items()}

    def check(self, subject_ids, rho_request):
        """Subjects that would exceed the budget (no state change)."""
        ch = self._charges(subject_ids, rho_request)
        tol = 1e-12 * self.rho_budget
        return sorted(k for k, r in ch.items() if self.spent_rho.get(k, 0.0) + r > self.rho_budget + tol), ch

    def submit(self, request_id, subject_ids, rho_request) -> LedgerDecision:
        """Decide and (if the request runs) charge, BEFORE the caller draws any noise."""
        if not rho_request > 0:
            raise ValueError("rho_request must be > 0")
        over, ch = self.check(subject_ids, rho_request)
        if over and self.policy == "refuse":
            dec = LedgerDecision(str(request_id), False, "retrain", False, over, {})
        else:
            for k, r in ch.items():
                self.spent_rho[k] = self.spent_rho.get(k, 0.0) + r
            dec = LedgerDecision(str(request_id), True, "cmr", bool(over), over, ch)
        self.events.append({"request_id": str(request_id), "rho_request": rho_request,
                            "n_subjects": len(ch), "allowed": dec.allowed, "flagged": dec.flagged,
                            "over_budget": over})
        if self.path:
            self.save(self.path)
        return dec

    # -- persistence
    def to_dict(self):
        return {"version": 1, "rho_budget": self.rho_budget, "scope": self.scope, "policy": self.policy,
                "group_size": self.group_size, "spent_rho": self.spent_rho, "events": self.events}

    def save(self, path):
        d = os.path.dirname(os.path.abspath(path))
        fd, tmp = tempfile.mkstemp(dir=d, prefix=".ledger-", suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(self.to_dict(), f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path, **override):
        d = json.load(open(path))
        led = cls(d["rho_budget"], d["scope"], d["policy"], d["group_size"], path=override.get("path", path))
        led.spent_rho = {k: float(v) for k, v in d["spent_rho"].items()}
        led.events = list(d["events"])
        return led


def accounted_cmr_replacement(ledger: PrivacyLedger, request_id, subject_ids, art, frame_F, y_F, n_f,
                              eps, delta, pool_factor, gamma, rng, sampler="discrete", dg_rng=None):
    """Run CMR only if the ledger admits the request; otherwise return None (caller retrains on R).
    The ledger is charged before `cmr_replacement` draws any noise."""
    from . import synth as SY
    if eps is None:
        raise ValueError("the exact-aggregate ablation (eps=None) is not private and cannot be accounted")
    if len(subject_ids) != len(y_F):
        raise ValueError("one subject id per forget record is required")
    dec = ledger.submit(request_id, subject_ids, cmr_request_rho(eps, delta))
    if not dec.allowed:
        return None, dec
    return SY.cmr_replacement(art, frame_F, y_F, n_f, eps, delta, pool_factor, gamma, rng,
                              sampler=sampler, dg_rng=dg_rng), dec

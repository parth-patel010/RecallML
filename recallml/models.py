"""Model adapters with a common interface.

All adapters expose: fit(X, y), predict_score(X) (P(y=1) for binary tasks,
prediction for regression), per_example_loss(X, y), and clone().
"""
from __future__ import annotations

import copy

import numpy as np
import torch
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

EPS = 1e-7
N_JOBS = 4


def per_example_loss(task, score, y):
    if task == "binary":
        p = np.clip(score, EPS, 1 - EPS)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return (score - y) ** 2


# --------------------------------------------------------------------------- linear
class LinearModel:
    """L2-regularised logistic regression (binary) or ridge regression (regression).

    Objective J(θ) = Σ_i ℓ_i(θ) + (λ/2)||w||², intercept unpenalised. Equivalent to
    sklearn LogisticRegression(C=1/λ) / Ridge(alpha=λ). Implemented directly so that
    removal updates (Newton step, sufficient statistics) are exactly consistent."""
    family = "linear"

    def __init__(self, task, lam=1.0, seed=0, tol=1e-10):
        self.task, self.lam, self.seed, self.tol = task, lam, seed, tol
        self.theta = None

    def clone(self):
        return copy.deepcopy(self)

    @staticmethod
    def _aug(X):
        return np.hstack([X, np.ones((len(X), 1))])

    def _reg(self, d):
        r = np.full(d, self.lam)
        r[-1] = 0.0
        return r

    # logistic objective
    def _obj(self, th, Xa, y):
        z = Xa @ th
        loss = np.logaddexp(0, z) - y * z
        r = self._reg(len(th))
        g = Xa.T @ (expit(z) - y) + r * th
        return loss.sum() + 0.5 * (r * th * th).sum(), g

    def hessian(self, X, y=None, theta=None):
        th = self.theta if theta is None else theta
        Xa = self._aug(X)
        if self.task == "binary":
            p = expit(Xa @ th)
            W = p * (1 - p)
            return (Xa * W[:, None]).T @ Xa
        return Xa.T @ Xa

    def grad_sum(self, X, y, theta=None):
        th = self.theta if theta is None else theta
        Xa = self._aug(X)
        if self.task == "binary":
            return Xa.T @ (expit(Xa @ th) - y)
        return Xa.T @ (Xa @ th - y)

    def fit(self, X, y, init=None):
        Xa = self._aug(X)
        d = Xa.shape[1]
        r = self._reg(d)
        if self.task == "binary":
            # damped Newton (IRLS) with backtracking; converges to the unique minimiser
            th = np.zeros(d) if init is None else init.copy()
            f, g = self._obj(th, Xa, y)
            self.n_iter = 0
            for it in range(100):
                if np.max(np.abs(g)) < self.tol * max(1.0, len(y)):
                    break
                p = expit(Xa @ th)
                Hm = (Xa * (p * (1 - p))[:, None]).T @ Xa + np.diag(r)
                step = np.linalg.solve(Hm, g)
                t = 1.0
                while True:
                    f_new, g_new = self._obj(th - t * step, Xa, y)
                    if f_new <= f - 1e-4 * t * (g @ step) or t < 1e-8:
                        break
                    t *= 0.5
                th, f, g = th - t * step, f_new, g_new
                self.n_iter = it + 1
            self.theta = th
        else:  # ridge via sufficient statistics A θ = b
            self.A = Xa.T @ Xa + np.diag(r)
            self.b = Xa.T @ y
            self.theta = np.linalg.solve(self.A, self.b)
            self.n_iter = 0
        return self

    def predict_score(self, X):
        z = self._aug(X) @ self.theta
        return expit(z) if self.task == "binary" else z


# --------------------------------------------------------------------------- forest
class ForestModel:
    family = "forest"

    def __init__(self, task, seed=0, n_estimators=100):
        self.task, self.seed, self.n_estimators = task, seed, n_estimators

    def clone(self):
        return ForestModel(self.task, self.seed, self.n_estimators)

    def fit(self, X, y):
        cls = RandomForestClassifier if self.task == "binary" else RandomForestRegressor
        kw = dict(max_features="sqrt") if self.task == "binary" else dict(max_features=0.5)
        self.m = cls(n_estimators=self.n_estimators, random_state=int(self.seed), n_jobs=N_JOBS, **kw)
        self.m.fit(X, y)
        return self

    def predict_score(self, X):
        if self.task == "binary":
            pr = self.m.predict_proba(X)
            return pr[:, list(self.m.classes_).index(1)] if 1 in self.m.classes_ else np.zeros(len(X))
        return self.m.predict(X)


# --------------------------------------------------------------------------- MLP
class _Net(torch.nn.Module):
    def __init__(self, d, h1=128, h2=64):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(d, h1), torch.nn.ReLU(),
                                        torch.nn.Linear(h1, h2), torch.nn.ReLU())
        self.head = torch.nn.Linear(h2, 1)

    def forward(self, x):
        return self.head(self.body(x)).squeeze(-1)


class MLPModel:
    family = "mlp"

    def __init__(self, task, seed=0, epochs=30, lr=1e-3, batch=128):
        self.task, self.seed, self.epochs, self.lr, self.batch = task, seed, epochs, lr, batch
        self.net = None

    def clone(self):
        c = MLPModel(self.task, self.seed, self.epochs, self.lr, self.batch)
        if self.net is not None:
            c.net = copy.deepcopy(self.net)
        return c

    def loss_fn(self, out, y, reduction="mean"):
        if self.task == "binary":
            return torch.nn.functional.binary_cross_entropy_with_logits(out, y, reduction=reduction)
        return torch.nn.functional.mse_loss(out, y, reduction=reduction)

    def fit(self, X, y, epochs=None, init_from=None, seed_offset=0):
        torch.manual_seed(int(self.seed) * 1000 + seed_offset)
        if init_from is None or self.net is None:
            self.net = _Net(X.shape[1])
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
        g = torch.Generator().manual_seed(int(self.seed) * 1000 + 7 + seed_offset)
        for _ in range(self.epochs if epochs is None else epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                self.loss_fn(self.net(Xt[b]), yt[b]).backward()
                opt.step()
        return self

    @torch.no_grad()
    def raw(self, X):
        self.net.eval()
        out = self.net(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)
        self.net.train()
        return out

    def predict_score(self, X):
        r = self.raw(X)
        return expit(r) if self.task == "binary" else r

    def last_layer_grads(self, X, y):
        """Per-example gradient of the loss w.r.t. the head (weights+bias): (n, h2+1)."""
        with torch.no_grad():
            self.net.eval()
            h = self.net.body(torch.tensor(X, dtype=torch.float32)).numpy().astype(np.float64)
            self.net.train()
        out = h @ self.net.head.weight.detach().numpy().ravel().astype(np.float64) + \
            float(self.net.head.bias.detach())
        r = (expit(out) - y) if self.task == "binary" else 2 * (out - y)
        return np.hstack([h * r[:, None], r[:, None]])


# --------------------------------------------------------------------------- SISA
class SISAEnsemble:
    """SISA (Bourtoule et al. 2021) without slicing: S disjoint shards, one
    constituent model per shard, aggregation by averaging scores."""
    family = "sisa"

    def __init__(self, factory, n_shards=5):
        self.factory, self.n_shards = factory, n_shards

    def assign(self, ids):
        from .data import stable_hash
        return np.array([stable_hash(str(i), "sisa-shard") % self.n_shards for i in ids])

    def fit(self, X, y, ids):
        self.shard_of = dict(zip(ids, self.assign(ids)))
        sh = self.assign(ids)
        self.models = [self.factory(k).fit(X[sh == k], y[sh == k]) for k in range(self.n_shards)]
        return self

    def clone(self):
        c = SISAEnsemble(self.factory, self.n_shards)
        c.shard_of = dict(self.shard_of)
        c.models = list(self.models)
        return c

    def predict_score(self, X):
        return np.mean([m.predict_score(X) for m in self.models], axis=0)


def make_model(family, task, seed):
    if family == "linear":
        return LinearModel(task, seed=seed)
    if family == "forest":
        return ForestModel(task, seed=seed)
    if family == "mlp":
        return MLPModel(task, seed=seed)
    raise ValueError(family)

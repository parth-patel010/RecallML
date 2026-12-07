import numpy as np
import torch

from recallml import models as MD
from recallml import unlearn as U
from recallml.preprocess import Encoder


def _data(toy):
    frame, y, ids = toy
    enc = Encoder(["x0", "x1", "x2", "x3"], ["c"]).fit(frame)
    return enc.transform(frame), y.astype(float), ids


def test_encoder_shapes(toy):
    frame, _, _ = toy
    enc = Encoder(["x0", "x1", "x2", "x3"], ["c"]).fit(frame)
    Z = enc.transform(frame)
    assert Z.shape == (len(frame), 7)
    assert np.allclose(Z[:, 4:].sum(1), 1.0)


def test_logistic_matches_sklearn(toy):
    from sklearn.linear_model import LogisticRegression
    Z, y, _ = _data(toy)
    m = MD.LinearModel("binary").fit(Z, y)
    s = LogisticRegression(C=1.0, tol=1e-12, max_iter=10000).fit(Z, y)
    assert np.allclose(m.theta[:-1], s.coef_.ravel(), atol=1e-4)


def test_ridge_suffstat_removal_is_exact(toy):
    Z, _, _ = _data(toy)
    yr = Z[:, 0] * 2 + 0.1 * np.random.default_rng(0).normal(size=len(Z))
    keep = np.arange(len(Z)) >= 50
    orig = MD.LinearModel("regression").fit(Z, yr)
    ref = MD.LinearModel("regression").fit(Z[keep], yr[keep])
    un = U.linear_newton(orig, Z[keep], yr[keep], Z[~keep], yr[~keep])
    assert np.allclose(un.theta, ref.theta, atol=1e-9)
    assert not np.allclose(orig.theta, ref.theta, atol=1e-9)


def test_logistic_newton_and_warmstart_close_to_retrain(toy):
    Z, y, _ = _data(toy)
    keep = np.arange(len(Z)) >= 30
    orig = MD.LinearModel("binary").fit(Z, y)
    ref = MD.LinearModel("binary").fit(Z[keep], y[keep])
    nt = U.linear_newton(orig, Z[keep], y[keep], Z[~keep], y[~keep])
    ws = U.linear_warmstart(orig, Z[keep], y[keep])
    d0 = np.linalg.norm(orig.theta - ref.theta)
    assert np.linalg.norm(nt.theta - ref.theta) < 0.05 * d0
    assert np.linalg.norm(ws.theta - ref.theta) < 1e-6
    assert orig.theta is not nt.theta


def test_replace_warmstart_equals_retrain_on_union(toy):
    Z, y, _ = _data(toy)
    keep = np.arange(len(Z)) >= 40
    XS, yS = Z[:40][::-1] + 0.01, 1 - y[:40]
    orig = MD.LinearModel("binary").fit(Z, y)
    fast = U.linear_replace_warmstart(orig, Z[keep], y[keep], XS, yS)
    full = MD.LinearModel("binary").fit(np.vstack([Z[keep], XS]), np.concatenate([y[keep], yS]))
    assert np.linalg.norm(fast.theta - full.theta) < 1e-6


def test_sisa_only_affected_shards_retrained(toy):
    Z, y, ids = _data(toy)
    fac = lambda k: MD.LinearModel("binary", seed=k)
    ens = MD.SISAEnsemble(fac, n_shards=4).fit(Z, y, ids)
    target = ids[:1]
    new, n_aff, secs = U.sisa_unlearn(ens, Z, y, ids, target, fac)
    k = ens.shard_of[target[0]]
    assert n_aff == 1 and len(secs) == 1
    for j in range(4):
        if j == k:
            assert new.models[j] is not ens.models[j]
        else:
            assert new.models[j] is ens.models[j]
    # the retrained shard equals a model fit on the shard minus the target
    sh = ens.assign(ids)
    msk = (sh == k) & (ids != target[0])
    ref = fac(k).fit(Z[msk], y[msk])
    assert np.allclose(new.models[k].theta, ref.theta)


def _mlp(toy):
    Z, y, _ = _data(toy)
    torch.set_num_threads(1)
    m = MD.MLPModel("binary", seed=0, epochs=5).fit(Z, y)
    return Z, y, m


def test_mlp_methods_do_not_mutate_original(toy):
    Z, y, m = _mlp(toy)
    before = [p.detach().clone() for p in m.net.parameters()]
    F, R = slice(0, 30), slice(30, None)
    outs = [U.mlp_finetune(m, Z[R], y[R], epochs=1),
            U.mlp_gradient_ascent(m, Z[F], y[F], epochs=1),
            U.mlp_gradient_difference(m, Z[R], y[R], Z[F], y[F], epochs=1),
            U.mlp_scrub(m, Z[R], y[R], Z[F], y[F], epochs=1)]
    for p, q in zip(before, m.net.parameters()):
        assert torch.equal(p, q)
    for o in outs:
        assert not np.allclose(o.predict_score(Z), m.predict_score(Z))


def test_gradient_ascent_increases_forget_loss(toy):
    Z, y, m = _mlp(toy)
    F = slice(0, 50)
    l0 = MD.per_example_loss("binary", m.predict_score(Z[F]), y[F]).mean()
    ga = U.mlp_gradient_ascent(m, Z[F], y[F], epochs=5, lr=1e-3)
    l1 = MD.per_example_loss("binary", ga.predict_score(Z[F]), y[F]).mean()
    assert l1 > l0


def test_mlp_training_is_seed_deterministic(toy):
    Z, y, _ = _data(toy)
    torch.set_num_threads(1)
    a = MD.MLPModel("binary", seed=3, epochs=2).fit(Z, y).predict_score(Z)
    b = MD.MLPModel("binary", seed=3, epochs=2).fit(Z, y).predict_score(Z)
    assert np.allclose(a, b)


def test_last_layer_grads_match_autograd(toy):
    Z, y, m = _mlp(toy)
    g = m.last_layer_grads(Z[:3], y[:3])
    x = torch.tensor(Z[:1], dtype=torch.float32)
    m.net.zero_grad()
    loss = m.loss_fn(m.net(x), torch.tensor(y[:1], dtype=torch.float32), reduction="sum")
    loss.backward()
    auto = np.concatenate([m.net.head.weight.grad.numpy().ravel(), m.net.head.bias.grad.numpy()])
    assert np.allclose(g[0], auto, atol=1e-4)

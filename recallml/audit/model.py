"""FR-1: audit a scikit-learn or PyTorch model before and after a deletion.

scikit-learn models (joblib / pickle, whole pipelines included) work as they are: shadow and
noise-floor models are clones of the audited estimator. Anything else needs a small adapter file:

    def load_model(path): ...                 # -> any object
    def predict(model, X): ...                # X: pandas DataFrame of features
                                              # -> (n, classes) probabilities, (n,) P(y=1), or (n,) values
    def train(X, y, seed): ...                # optional -> model; enables online LiRA and the noise floor

Loading a pickle or an adapter runs code from that file. Audit only models you trust."""
from __future__ import annotations

import importlib.util
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import mia
from . import certificate as C
from . import decision as D

ATTACKS = ("loss", "online-lira", "difference")
NOT_RUN = [
    {"name": "white-box attacks", "reason": "only model outputs are examined, not weights or gradients"},
    {"name": "trained attack classifiers and adaptive attackers", "reason": "not implemented"},
]


class AuditError(Exception):
    """The audit cannot run as asked; the message says what to change."""


# --------------------------------------------------------------------------- models
class SklearnBackend:
    packages = ("scikit-learn", "numpy", "scipy")

    def __init__(self, path):
        self.template = self.load_model(path)
        self.classification = hasattr(self.template, "predict_proba")
        self.can_train = hasattr(self.template, "get_params") and hasattr(self.template, "fit")

    @staticmethod
    def load_model(path):
        import joblib
        try:
            m = joblib.load(path)
        except Exception as e:
            raise AuditError(f"cannot load {path} as a scikit-learn model ({type(e).__name__}: {e}). For PyTorch or "
                             "other models pass --adapter") from e
        if not hasattr(m, "predict"):
            raise AuditError(f"{path} holds a {type(m).__name__}, which has no predict(); pass --adapter")
        return m

    def train(self, X, y, seed):
        from sklearn.base import clone
        m = clone(self.template)
        m.set_params(**{k: int(seed) for k in m.get_params() if k == "random_state" or k.endswith("__random_state")})
        return m.fit(X, y)

    def scores(self, model, X, y):
        """-> (P(true class), ones) for classifiers, (prediction, target) for regressors."""
        if not self.classification:
            return np.asarray(model.predict(X), float).ravel(), np.asarray(y, float)
        proba, classes = np.asarray(model.predict_proba(X), float), list(model.classes_)
        col = pd.Series(np.asarray(y)).map({c: i for i, c in enumerate(classes)})
        hit = col.notna().to_numpy()                       # a class this model never saw gets probability 0
        p = np.zeros(len(y))
        p[hit] = proba[np.flatnonzero(hit), col[hit].astype(int)]
        return p, np.ones(len(y))


class AdapterBackend:
    packages = ("torch", "numpy", "scipy")

    def __init__(self, adapter, task):
        spec = importlib.util.spec_from_file_location("recallml_user_adapter", adapter)
        if spec is None or not Path(adapter).is_file():
            raise AuditError(f"cannot read adapter {adapter}")
        self.mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mod)
        for f in ("load_model", "predict"):
            if not callable(getattr(self.mod, f, None)):
                raise AuditError(f"adapter {adapter} must define {f}()")
        self.can_train = callable(getattr(self.mod, "train", None))
        self.classification = task != "regression"
        self.load_model = self.mod.load_model
        self.train = lambda X, y, seed: self.mod.train(X, y, int(seed))

    def scores(self, model, X, y):
        out = np.asarray(self.mod.predict(model, X), float)
        if len(out) != len(X):
            raise AuditError(f"adapter predict() returned {len(out)} rows for {len(X)} records")
        if not self.classification:
            return out.ravel(), np.asarray(y, float)
        if out.min() < -1e-6 or out.max() > 1 + 1e-6:
            raise AuditError("adapter predict() must return probabilities between 0 and 1 (for regression pass "
                             "--task regression)")
        yi = np.asarray(y)
        n_classes = 2 if out.ndim == 1 or out.shape[1] == 1 else out.shape[1]
        if not np.issubdtype(yi.dtype, np.number) or not np.isin(yi, np.arange(n_classes)).all():
            raise AuditError(f"with an adapter, class labels must be integers 0..{n_classes - 1}")
        yi = yi.astype(int)
        if out.ndim == 1 or out.shape[1] == 1:
            p1 = out.ravel()
            return np.where(yi == 1, p1, 1 - p1), np.ones(len(yi))
        return out[np.arange(len(yi)), yi], np.ones(len(yi))


# --------------------------------------------------------------------------- data
def read_table(path, id_col):
    try:
        if str(path).endswith(".parquet"):
            df = pd.read_parquet(path)
            df[id_col] = df[id_col].astype(str)
        else:
            df = pd.read_csv(path, dtype={id_col: str})
            df[id_col]                                          # KeyError if missing
    except KeyError:
        raise AuditError(f"{path} has no '{id_col}' column (set --id-column)") from None
    if df[id_col].isna().any() or df[id_col].duplicated().any():
        raise AuditError(f"{path}: ids in '{id_col}' must be present and unique")
    return df


def read_ids(path, id_col):
    """One id per row; the id column if the file has it, otherwise the only column (header optional)."""
    df = pd.read_csv(path, dtype=str, header=None, skip_blank_lines=True)
    head = [str(v) for v in df.iloc[0]]
    if id_col in head:
        s = df.iloc[1:, head.index(id_col)]
    elif df.shape[1] == 1:
        s = df.iloc[:, 0]
    else:
        raise AuditError(f"{path} has several columns and none is named '{id_col}'")
    if s.isna().any():
        raise AuditError(f"{path} has rows without an id")
    ids = list(dict.fromkeys(s.str.strip()))
    if not ids:
        raise AuditError(f"{path} lists no ids")
    return ids


# --------------------------------------------------------------------------- audit
def audit_model(model_before, model_after, reference, data, holdout, forget_ids, *, id_col="id", label_col="label",
                attacks=None, shadows=64, noise_paths=(), noise_seeds=3, adapter=None, task=None,
                method="other", margin=0.05, seed=0, progress=lambda s: None):
    """Run the audit. Returns (certificate body without request id, working details)."""
    t0, timing = time.perf_counter(), {}
    back = AdapterBackend(adapter, task) if adapter else SklearnBackend(model_after)
    if task == "classification" and not back.classification:
        raise AuditError("--task classification needs a model with predict_proba()")
    if task == "regression":
        back.classification = False
    wanted = list(attacks or ATTACKS)
    if set(wanted) - set(ATTACKS):
        raise AuditError(f"unknown attack {sorted(set(wanted) - set(ATTACKS))}; choose from {', '.join(ATTACKS)}")
    not_run = [{"name": a, "reason": "not requested"} for a in ATTACKS if a not in wanted]
    if "online-lira" in wanted and not back.can_train:
        why = "needs shadow models, and the audited model cannot be retrained here (adapter without train())"
        if attacks:
            raise AuditError(f"online-lira {why}")
        wanted.remove("online-lira")
        not_run.append({"name": "online-lira", "reason": why})
    if shadows < 4 or shadows % 2:
        raise AuditError("--shadows must be an even number of at least 4")

    train, hold = read_table(data, id_col), read_table(holdout, id_col)
    for df, p in ((train, data), (hold, holdout)):
        if label_col not in df:
            raise AuditError(f"{p} has no '{label_col}' column (set --label-column)")
    feats = [c for c in train.columns if c not in (id_col, label_col)]
    if set(feats) - set(hold.columns):
        raise AuditError(f"holdout lacks columns {sorted(set(feats) - set(hold.columns))}")
    ids = read_ids(forget_ids, id_col)
    is_f = train[id_col].isin(ids).to_numpy()
    if is_f.sum() != len(ids):
        raise AuditError(f"{len(ids) - int(is_f.sum())} of {len(ids)} deleted ids are not in {data}. The audit needs the "
                         "original training table, including the deleted records")
    if hold[id_col].isin(train[id_col]).any():
        raise AuditError("some holdout ids are also training ids; the holdout must never have been trained on")
    if is_f.all():
        raise AuditError("every training record is deleted; there is nothing to compare with")
    F, R = train[is_f], train[~is_f]
    targets = pd.concat([F, hold], ignore_index=True)
    XT, yT, nf = targets[feats], targets[label_col].to_numpy(), len(F)
    idx_f, idx_t = np.arange(nf), np.arange(nf, len(targets))

    limits = []
    hashes = {"model_before_sha256": C.sha256_path(model_before), "model_after_sha256": C.sha256_path(model_after),
              "reference_sha256": C.sha256_path(reference), "forget_ids_sha256": C.sha256_path(forget_ids),
              "training_data_sha256": C.sha256_path(data), "holdout_sha256": C.sha256_path(holdout)}
    if adapter:
        hashes["adapter_sha256"] = C.sha256_path(adapter)
    for i, p in enumerate(noise_paths, 1):
        hashes[f"noise_floor_{i}_sha256"] = C.sha256_path(p)

    # -- score every model on the same records
    paths = {"before": model_before, "after": model_after, "reference": reference}
    models = {k: back.load_model(p) for k, p in paths.items()}
    noise = [back.load_model(p) for p in noise_paths]
    if not noise and noise_seeds and back.can_train:
        t = time.perf_counter()
        noise = [back.train(R[feats], R[label_col].to_numpy(), seed + 9001 + k) for k in range(noise_seeds)]
        timing["one_retrain_seconds"] = (time.perf_counter() - t) / noise_seeds
        progress(f"trained {noise_seeds} noise-floor model(s), {timing['one_retrain_seconds']:.1f}s each")

    def signals(m):
        s, y = back.scores(m, XT, yT)
        if not np.isfinite(s).all():
            raise AuditError("a model returned NaN or infinite outputs")
        kind = "binary" if back.classification else "regression"
        return {"phi": mia.phi(kind, s, y), "loss": -mia.per_example_loss(kind, s, y), "raw": (s, y)}

    sig = {k: signals(m) for k, m in models.items()}
    nsig = [signals(m) for m in noise]

    lira = None
    if "online-lira" in wanted:
        t = time.perf_counter()
        inc = mia.balanced_inclusion(shadows, len(targets), np.random.default_rng([seed, 4242]))
        ph = []
        for k in range(shadows):
            tr = pd.concat([R, targets[inc[k]]], ignore_index=True)
            ph.append(signals(back.train(tr[feats], tr[label_col].to_numpy(), seed + 1000 + k))["phi"])
            if (k + 1) % 16 == 0 or k + 1 == shadows:
                progress(f"trained {k + 1}/{shadows} shadow models")
        lira = mia.OnlineLiRA(np.stack(ph), inc)
        timing["shadow_seconds"] = time.perf_counter() - t
    split = lambda s: (s[idx_f], s[idx_t])
    calibrated = (lambda s: lira.scores(s["phi"], np.arange(len(targets)))) if lira else (lambda s: s["phi"])

    results = []
    score_fns = {"loss": lambda s: s["loss"], "online-lira": calibrated}
    for a in wanted:
        if a == "difference":
            f = lambda s: split(calibrated(sig["before"]) - calibrated(s))
            r = D.judge("before_after_difference", D.UPDATE, f(sig["after"]), f(sig["reference"]),
                        noise=[f(n) for n in nsig], margin=margin)
        else:
            f = lambda s, g=score_fns[a]: split(g(s))
            name = {"loss": "loss_threshold", "online-lira": f"online_lira_{shadows}"}[a]
            r = D.judge(name, D.RESIDUAL, f(sig["after"]), f(sig["reference"]), f(sig["before"]),
                        [f(n) for n in nsig], margin)
        results.append(r)
    verdict, reasons = D.verdict(results, nf, len(hold), margin)

    # -- situations in which the comparison itself means little
    same = lambda a, b: hashes[f"{a}_sha256"] == hashes[f"{b}_sha256"]
    if same("model_after", "reference") or same("model_before", "reference"):
        which = "after" if same("model_after", "reference") else "before"
        verdict = D.UNSURE
        reasons = [f"the reference is the same file as the model {which} the deletion, so the comparison is empty; "
                   "train the reference separately, without the deleted records"]
    if same("model_before", "model_after"):
        reasons.append("the model file did not change between before and after")
    cols = feats + [label_col]
    twins = int(F[cols].apply(tuple, axis=1).isin(set(R[cols].itertuples(index=False, name=None))).sum())
    if twins:
        limits.append(f"{twins} deleted record(s) have an identical copy under another id among the retained records; "
                      "the model may still legitimately know their content")
    for r in results:
        if r["role"] == D.UPDATE:
            lo = D.auc_ci(*split(calibrated(sig["before"]) - calibrated(sig["reference"])))[1]
            if lo > 0.5:
                limits.append("anyone who can query the model both before and after the update can partly tell which "
                              f"records were deleted (AUC {r['reference_auc']:.3f} even for the reference); restrict "
                              "access to old versions")
    if not nsig:
        limits.append("no noise-floor model was available, so ordinary retraining variation was not measured")
    limits += [
        "passing the listed attacks is evidence against those attacks only; stronger or different attacks may succeed",
        "the reference and the holdout are taken as given: the operator states that neither the reference nor the "
        "holdout ever involved training on the deleted or holdout records",
        "results are averages over the deleted records; a few individual records may still be exposed",
        "copies of the data in backups, logs, vector stores, features or other models were not examined",
        "the deletion method is as declared by the operator and was not verified",
    ]
    (sa, ya), (sr, _) = sig["after"]["raw"], sig["reference"]["raw"]
    if back.classification:
        # top-1 accuracy needs the full distribution, so report the mean probability of the true class
        util = {"metric": "mean_probability_of_true_class", "after": sa[idx_t].mean(), "reference": sr[idx_t].mean()}
    else:
        rmse = lambda s: float(np.sqrt(np.mean((s[idx_t] - ya[idx_t]) ** 2)))
        util = {"metric": "rmse", "after": rmse(sa), "reference": rmse(sr)}
    body = {
        "audit_type": "model", "artifacts": hashes, "method": method, "assurance_tier": "behavioural",
        "attacks": results, "attacks_not_run": not_run + NOT_RUN, "utility": util, "verdict": verdict,
        "reasons": reasons, "known_limitations": limits,
        "parameters": {"n_deleted": nf, "n_holdout": len(hold), "n_retained": len(R), "margin": margin, "seed": seed,
                       "shadows": shadows if lira else 0, "noise_floor_models": len(noise)},
        "software": C.software_versions(*back.packages),
    }
    timing["total_seconds"] = time.perf_counter() - t0
    return body, {"timing": timing, "inputs": {k: str(v) for k, v in paths.items()} |
                  {"data": str(data), "holdout": str(holdout), "forget_ids": str(forget_ids)}}

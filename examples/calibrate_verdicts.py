"""How often is the verdict wrong when we know the truth? Repeats the model audit on synthetic data.

  honest   the updated model is a genuine retrain without the deleted records  -> leakage_detected is a false alarm
  half     the update silently kept half of the deleted records                -> no_detectable_leakage is a miss
  noop     retrained with another seed on ALL records                          -> no_detectable_leakage is a miss

Small forests and 8 shadow models keep this quick; it checks the decision rule, not attack strength.
    python examples/calibrate_verdicts.py [repeats] [processes]"""
import sys
import tempfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from recallml.audit.model import audit_model


def one(job):
    nf, scenario, rep = job
    rng = np.random.default_rng([nf, rep])
    X = rng.normal(size=(1000, 6))
    y = (rng.random(1000) < 1 / (1 + np.exp(-(X[:, 0] - X[:, 1])))).astype(int)
    df = pd.DataFrame(X, columns=list("abcdef")).assign(label=y, id=[f"r{i}" for i in range(1000)])
    train, hold = df[:600], df[600:]
    keep = train[nf:]
    fit = lambda t, s: RandomForestClassifier(25, random_state=s).fit(t[list("abcdef")], t.label)
    after = {"honest": keep, "half": train[nf // 2:], "noop": train}[scenario]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for name, m in (("b", fit(train, 1)), ("r", fit(keep, 2)), ("a", fit(after, 3))):
            joblib.dump(m, d / name)
        train.to_csv(d / "t.csv", index=False)
        hold.to_csv(d / "h.csv", index=False)
        train[["id"]][:nf].to_csv(d / "f.csv", index=False)
        body, _ = audit_model(d / "b", d / "a", d / "r", d / "t.csv", d / "h.csv", d / "f.csv", shadows=8, seed=rep)
    return nf, scenario, body["verdict"]


if __name__ == "__main__":
    reps, procs = int(sys.argv[1]) if len(sys.argv) > 1 else 40, int(sys.argv[2]) if len(sys.argv) > 2 else 4
    jobs = [(nf, s, r) for nf in (20, 60, 200) for s in ("honest", "half", "noop") for r in range(reps)]
    with Pool(procs) as pool:
        c = Counter(pool.imap_unordered(one, jobs, chunksize=4))
    names = ("leakage_detected", "inconclusive", "no_detectable_leakage")
    print(f"{'deleted':>7} {'truth':>7} " + " ".join(f"{n:>22}" for n in names) + f"   (of {reps})")
    for nf in (20, 60, 200):
        for s in ("honest", "half", "noop"):
            print(f"{nf:>7} {s:>7} " + " ".join(f"{c[(nf, s, n)]:>22}" for n in names))

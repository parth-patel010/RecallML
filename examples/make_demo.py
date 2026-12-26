"""Write a small synthetic deletion scenario to a directory (no downloads):

train.csv, holdout.csv, forget_ids.csv
before.joblib      trained on everything
reference.joblib   retrained without the deleted records
after_good.joblib  a separate honest retrain (other seed)
after_leaky.joblib "deletion" that only added trees and kept the ones that saw the records"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


def main(out, n=1500, n_forget=150, n_holdout=600, seed=0):
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    def table(k, tag):
        X = rng.normal(size=(k, 8))
        p = 1 / (1 + np.exp(-(X[:, 0] - 0.7 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3])))
        df = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
        df.insert(0, "id", [f"{tag}-{i:05d}" for i in range(k)])
        df["label"] = (rng.random(k) < p).astype(int)
        return df

    train, hold = table(n, "cust"), table(n_holdout, "hold")
    forget = rng.choice(n, n_forget, replace=False)
    keep = train.drop(index=forget)
    xy = lambda t: (t.drop(columns=["id", "label"]), t["label"])
    forest = lambda s, k=60: RandomForestClassifier(n_estimators=k, random_state=s, n_jobs=1)
    before = forest(1).fit(*xy(train))
    joblib.dump(before, d / "before.joblib")
    joblib.dump(forest(2).fit(*xy(keep)), d / "reference.joblib")
    joblib.dump(forest(3).fit(*xy(keep)), d / "after_good.joblib")
    leaky = forest(1).fit(*xy(train))
    leaky.set_params(warm_start=True, n_estimators=90).fit(*xy(keep))
    joblib.dump(leaky, d / "after_leaky.joblib")
    train.to_csv(d / "train.csv", index=False)
    hold.to_csv(d / "holdout.csv", index=False)
    train.loc[sorted(forget), ["id"]].to_csv(d / "forget_ids.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])

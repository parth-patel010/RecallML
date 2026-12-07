"""Dataset loading with stable record IDs.

Every raw row receives a stable ID derived from the dataset name and its row
index in the *raw source file* (e.g. ``adult-000123``). IDs never depend on a
random seed, so the same record has the same ID in every run.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

ADULT_COLS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
              "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
              "hours_per_week", "native_country", "income"]


@dataclass
class TabularDataset:
    name: str
    task: str                      # "binary" or "regression"
    frame: pd.DataFrame            # raw feature columns (no target)
    y: np.ndarray                  # target (0/1 int for binary, float for regression)
    ids: np.ndarray                # stable string record IDs
    numeric: list = field(default_factory=list)
    categorical: list = field(default_factory=list)
    notes: str = ""


def _read_arff_numeric(path: str) -> pd.DataFrame:
    names, skip = [], 0
    with open(path, "r") as fh:
        for i, line in enumerate(fh):
            s = line.strip()
            if s.lower().startswith("@attribute"):
                names.append(s.split()[1].strip("'\""))
            if s.lower().startswith("@data"):
                skip = i + 1
                break
    df = pd.read_csv(path, skiprows=skip, header=None, names=names, quotechar="'",
                     comment="%", skip_blank_lines=True)
    return df


def stable_hash(s: str, salt: str = "") -> int:
    return int(hashlib.sha256((salt + "|" + s).encode()).hexdigest()[:15], 16)


def _hash_subsample(ids: np.ndarray, n: int, salt: str) -> np.ndarray:
    """Seed-free deterministic subsample: keep the n IDs with the smallest hash."""
    h = np.array([stable_hash(i, salt) for i in ids])
    return np.sort(np.argsort(h, kind="stable")[:n])


def load_adult(n_max: int | None = 20000) -> TabularDataset:
    a = pd.read_csv(os.path.join(DATA_DIR, "adult.data"), header=None, names=ADULT_COLS,
                    skipinitialspace=True, na_values="?")
    b = pd.read_csv(os.path.join(DATA_DIR, "adult.test"), header=None, names=ADULT_COLS,
                    skipinitialspace=True, na_values="?", skiprows=1)
    a["_src"] = [f"adult-train-{i:06d}" for i in range(len(a))]
    b["_src"] = [f"adult-test-{i:06d}" for i in range(len(b))]
    df = pd.concat([a, b], ignore_index=True)
    df["income"] = df["income"].str.replace(".", "", regex=False).str.strip()
    y = (df["income"] == ">50K").astype(int).to_numpy()
    ids = df["_src"].to_numpy()
    cat = ["workclass", "education", "marital_status", "occupation", "relationship", "race",
           "sex", "native_country"]
    num = ["age", "fnlwgt", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
    X = df[num + cat].copy()
    for c in cat:
        X[c] = X[c].fillna("missing").astype(str)
    notes = "UCI Adult (adult.data + adult.test pooled, 48,842 rows)"
    if n_max is not None and len(X) > n_max:
        keep = _hash_subsample(ids, n_max, "adult")
        X, y, ids = X.iloc[keep].reset_index(drop=True), y[keep], ids[keep]
        notes += f"; deterministic hash subsample to {n_max} rows for CPU budget"
    return TabularDataset("adult", "binary", X, y, ids, num, cat, notes)


def load_creditcard(n_max: int | None = 25000) -> TabularDataset:
    cache = os.path.join(DATA_DIR, "creditcard.csv.gz")
    if os.path.exists(cache):
        df = pd.read_csv(cache)
    else:
        df = _read_arff_numeric(os.path.join(DATA_DIR, "creditcard.arff"))
        df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)
        df.to_csv(cache, index=False, compression="gzip")
    ids = np.array([f"ccfraud-{i:06d}" for i in range(len(df))])
    y = df["Class"].to_numpy().astype(int)
    num = [c for c in df.columns if c != "Class"]
    X = df[num].copy()
    notes = f"ULB Credit Card Fraud via OpenML id 1597 ({len(df):,} rows, {y.sum()} frauds)"
    if n_max is not None and len(X) > n_max:
        pos = np.where(y == 1)[0]
        neg = np.where(y == 0)[0]
        keep_neg = neg[_hash_subsample(ids[neg], n_max - len(pos), "ccfraud")]
        keep = np.sort(np.concatenate([pos, keep_neg]))
        X, y, ids = X.iloc[keep].reset_index(drop=True), y[keep], ids[keep]
        notes += (f"; kept all {len(pos)} frauds + deterministic hash subsample of "
                  f"{len(keep_neg):,} non-frauds ({100*y.mean():.2f}% fraud) for CPU budget")
    return TabularDataset("creditcard", "binary", X, y, ids, num, [], notes)


def load_housing() -> TabularDataset:
    df = _read_arff_numeric(os.path.join(DATA_DIR, "houses.arff"))
    ids = np.array([f"calhousing-{i:06d}" for i in range(len(df))])
    # target in units of $100k, matching sklearn's fetch_california_housing convention
    y = (df["median_house_value"].to_numpy() / 1e5).astype(float)
    num = [c for c in df.columns if c != "median_house_value"]
    X = df[num].copy()
    # log-transform heavy-tailed count features (deterministic, data-independent)
    for c in ["total_rooms", "total_bedrooms", "population", "households"]:
        X[c] = np.log1p(X[c])
    notes = "California Housing (Pace & Barry 1997) via OpenML id 537, 20,640 rows, full"
    return TabularDataset("housing", "regression", X, y, ids, num, [], notes)


LOADERS = {"adult": load_adult, "creditcard": load_creditcard, "housing": load_housing}


def load(name: str) -> TabularDataset:
    return LOADERS[name]()

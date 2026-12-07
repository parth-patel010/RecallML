"""Fixed feature encoder (one-hot + standardisation).

The encoder is fit once on the *training pool* and then frozen; the original
model, the retrain reference and every unlearning method share it, so all model
differences come from training. (The forget set's contribution to these
column statistics is not removed; see the paper's limitations.)"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Encoder:
    def __init__(self, numeric, categorical):
        self.numeric, self.categorical = list(numeric), list(categorical)

    def fit(self, frame: pd.DataFrame):
        X = frame[self.numeric].to_numpy(float)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8
        self.levels = {c: sorted(frame[c].astype(str).unique()) for c in self.categorical}
        self.dim = len(self.numeric) + sum(len(v) for v in self.levels.values())
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        parts = [(frame[self.numeric].to_numpy(float) - self.mu) / self.sd]
        for c in self.categorical:
            lv = self.levels[c]
            idx = {v: i for i, v in enumerate(lv)}
            col = frame[c].astype(str).map(idx).fillna(-1).to_numpy(int)
            oh = np.zeros((len(frame), len(lv)))
            ok = col >= 0
            oh[np.where(ok)[0], col[ok]] = 1.0
            parts.append(oh)
        return np.hstack(parts).astype(np.float64)

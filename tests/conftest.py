import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def toy():
    """Small synthetic tabular dataset with stable IDs (no downloads needed)."""
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 4))
    cat = rng.choice(["a", "b", "c"], size=n)
    logit = X[:, 0] - 0.5 * X[:, 1] + (cat == "a") * 1.0
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    frame = pd.DataFrame(X, columns=["x0", "x1", "x2", "x3"])
    frame["c"] = cat
    ids = np.array([f"toy-{i:06d}" for i in range(n)])
    return frame, y, ids

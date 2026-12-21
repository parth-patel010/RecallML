"""Controlled cohort-type & tilt-strength ablation study for RecallSynth-CMR (v0.2.5).

Protocol (locked before running):
  - 3 datasets: adult (binary), creditcard (binary), housing (regression)
  - 3 model families: linear, forest, mlp (identical hyperparameters to configs/main.json)
  - 4 deletion patterns (matched cohort size = 5% of training pool):
      * random          : all 3 datasets (control)
      * label_skewed    : adult (80% y=1), creditcard (50% of pool frauds, ~10x base rate),
                          housing (80% top-quartile target y>=Q75)
      * feature_skewed  : all 3 datasets (top 5% of age / Amount / median_income)
      * geo_clustered   : housing ONLY (nearest 5% in physical lat/lon; never manufactured)
  - Controlled 3-method primary comparison on identical cohorts, seeds, and retain-only encoder:
      * retrain         : full retraining on retain set R
      * copula          : retain-only Gaussian copula replacement + retrain
      * cmr             : RecallSynth-CMR (eps=1.0, delta=1e-5, tilt=1.0, discrete sampler) + retrain
  - Tilt-strength ablation on the exact same cohorts and seeds:
      * cmr_tilt0       : DP forget stratum counts only, uniform within-stratum weights (tilt=0.0)
      * cmr_tilt0.25    : DP counts + sums, tilt_strength=0.25
      * cmr_tilt0.5     : DP counts + sums, tilt_strength=0.5
      * cmr_tilt2.0     : DP counts + sums, tilt_strength=2.0
      * cmr_nodp        : exact oracle counts + sums (eps=None), tilt_strength=1.0
  - Primary utility metric (matching experiments/analyze.py):
      * binary: test_acc * 100 (pp)
      * regression: test_r2 * 100 (pp)

Usage:
  python3 experiments/run_cohort_study.py --seeds 0..19 --out results/raw_cohort
  python3 experiments/run_cohort_study.py --datasets adult --seeds 0..19 --out results/raw_cohort/part_adult
  python3 experiments/run_cohort_study.py --merge results/raw_cohort
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import scipy
import sklearn
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from recallml import data as D  # noqa: E402
from recallml import metrics as M  # noqa: E402
from recallml import models as MD  # noqa: E402
from recallml import splits as S  # noqa: E402
from recallml import synth as SY  # noqa: E402

PATTERN_CODE = {"random": 1, "label_skewed": 2, "feature_skewed": 3, "geo_clustered": 4}

# Locked replacement variants: (name, group, eps_mode, tilt_strength, use_forget_counts)
# eps_mode: "dp" uses cfg["dp"]["eps_per_release"], "none" uses exact oracle aggregates
VARIANTS = [
    ("copula",       "main",     "none", 0.0,  False),
    ("cmr",          "main",     "dp",   1.0,  True),
    ("cmr_tilt0",    "ablation", "dp",   0.0,  True),
    ("cmr_tilt0.25", "ablation", "dp",   0.25, True),
    ("cmr_tilt0.5",  "ablation", "dp",   0.5,  True),
    ("cmr_tilt2.0",  "ablation", "dp",   2.0,  True),
    ("cmr_nodp",     "ablation", "none", 1.0,  True),
]


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t0


def parse_seeds(spec: list[str]) -> list[int]:
    out: list[int] = []
    for item in spec:
        if ".." in item:
            lo, hi = item.split("..", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(item))
    return out


def eval_model(task, model, Xt, yt, sub_mask, ref_scores, y_scale):
    st = model.predict_score(Xt)
    out = M.utility(task, st, yt, "test") | M.calibration(task, st, yt)
    if ref_scores is not None:
        out |= M.reference_distance(task, st, ref_scores, "test", y_scale)
    else:
        out |= M.reference_distance(task, st, st, "test", y_scale)
    if sub_mask is not None and int(np.sum(sub_mask)) >= 20:
        out |= M.utility(task, st[sub_mask], yt[sub_mask], "sub")
    else:
        out["sub_acc" if task == "binary" else "sub_rmse"] = np.nan
        out["sub_f1" if task == "binary" else "sub_r2"] = np.nan
    return out, st


def run_study(cfg, datasets, seeds, out_dir, cohort_frac=0.05, sampler="discrete", threads=2):
    torch.set_num_threads(threads)
    MD.N_JOBS = threads
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "cohort.csv")
    meta = {
        "protocol_version": "v0.2.5",
        "cohort_frac": cohort_frac,
        "sampler": sampler,
        "datasets": datasets,
        "patterns_by_dataset": {d: S.COHORT_PATTERNS[d] for d in datasets},
        "feature_skew_col": {d: S.FEATURE_SKEW_COL[d] for d in datasets},
        "families": cfg["families"],
        "seeds": seeds,
        "variants": [v[0] for v in VARIANTS],
        "dp": cfg["dp"],
        "synth_pool_factor": cfg["synth_pool_factor"],
        "tilt_gamma": cfg["tilt_gamma"],
        "primary_metric": {"binary": "test_acc * 100", "regression": "test_r2 * 100"},
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "cpu_count": os.cpu_count(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
    }

    rows = []
    eps_dp = cfg["dp"]["eps_per_release"]
    delta = cfg["dp"]["delta"]
    clip_q = cfg["dp"]["clip_quantile"]
    pool_factor = cfg["synth_pool_factor"]
    gamma = cfg["tilt_gamma"]

    for dname in datasets:
        ds = D.load(dname)
        task = ds.task
        y = ds.y.astype(float)
        patterns = S.COHORT_PATTERNS[dname]
        for seed in seeds:
            part = S.train_test_split_ids(ds.ids, seed, cfg["test_frac"])
            pool, test = part.pool, part.test
            n_pool = len(pool)
            n_forget = int(round(cohort_frac * n_pool))
            yt = y[test]
            y_scale = float(np.std(yt)) if task == "regression" else 1.0

            for pat in patterns:
                F, sub_mask, pmeta = S.select_cohort(ds, pool, test, pat, n_forget, seed)
                assert len(F) == n_forget, f"Cohort size mismatch: {len(F)} != {n_forget}"
                R = S.retain_of(pool, F)
                frR = ds.frame.iloc[R].reset_index(drop=True)
                frF = ds.frame.iloc[F].reset_index(drop=True)
                yR, yF = y[R], y[F]

                # Retain-only artefacts built ONCE per (dataset, seed, pattern)
                art_rng = np.random.default_rng(100_000 * seed + 1_000 * PATTERN_CODE[pat] + 17)
                with Timer() as t_art:
                    art = SY.CMRArtifacts(frR, yR, task, ds.numeric, ds.categorical, clip_q, rng=art_rng)
                enc_R = art.encoder
                XR = enc_R.transform(frR)
                Xt = enc_R.transform(ds.frame.iloc[test])

                # Build all synthetic replacement datasets ONCE per (dataset, seed, pattern)
                synth_data = {}
                for vi, (vname, vgroup, eps_mode, tstr, use_fc) in enumerate(VARIANTS):
                    vrng = np.random.default_rng(200_000 * seed + 2_000 * PATTERN_CODE[pat] + 31 * vi + 7)
                    dg_seed = 300_000 * seed + 3_000 * PATTERN_CODE[pat] + 43 * vi + 11
                    eps = eps_dp if eps_mode == "dp" else None
                    kw = {} if (sampler == "ideal" or eps is None) else dict(sampler=sampler, dg_rng=random.Random(dg_seed))
                    with Timer() as t_gen:
                        fS, yS = SY.cmr_replacement(
                            art, frF, yF, n_forget, eps, delta, pool_factor, gamma, vrng,
                            tilt_strength=tstr, use_forget_counts=use_fc, **kw
                        )
                    XS = enc_R.transform(fS)
                    synth_data[vname] = (XS, yS, t_gen.s + t_art.s, vgroup, tstr, eps)

                base = dict(
                    dataset=dname, task=task, pattern=pat, seed=seed,
                    n_pool=n_pool, n_test=len(test), n_forget=len(F),
                    n_sub=int(np.sum(sub_mask)) if sub_mask is not None else 0,
                    forget_y_mean=float(np.mean(yF)),
                    retain_y_mean=float(np.mean(yR)),
                    cohort_meta=json.dumps(pmeta, sort_keys=True),
                )

                for fam in cfg["families"]:
                    # Reference: full retraining on R with the exact same retain-only encoder
                    with Timer() as t_ref:
                        ref = MD.make_model(fam, task, seed).fit(XR, yR)
                    ref_met, ref_scores = eval_model(task, ref, Xt, yt, sub_mask, None, y_scale)
                    rows.append(base | dict(
                        family=fam, method="retrain", group="baseline",
                        tilt_strength=np.nan, eps=np.nan, seconds=t_ref.s,
                        synth_y_mean=np.nan,
                    ) | ref_met)

                    for vname, (XS, yS, gsec, vgroup, tstr, eps) in synth_data.items():
                        XRS = np.vstack([XR, XS])
                        yRS = np.concatenate([yR, yS])
                        with Timer() as t_fit:
                            m = MD.make_model(fam, task, seed).fit(XRS, yRS)
                        met, _ = eval_model(task, m, Xt, yt, sub_mask, ref_scores, y_scale)
                        rows.append(base | dict(
                            family=fam, method=vname, group=vgroup,
                            tilt_strength=float(tstr), eps=(np.nan if eps is None else float(eps)),
                            seconds=t_fit.s + gsec,
                            synth_y_mean=float(np.mean(yS)),
                        ) | met)

                print(f"[{dname} s={seed:02d} {pat:14s}] |F|={n_forget} n_sub={base['n_sub']:4d} done", flush=True)
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    meta["n_rows"] = len(rows)
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)
    print(f"Wrote {len(rows)} rows to {csv_path}")


def merge_parts(out_dir: str):
    parts = sorted(glob.glob(os.path.join(out_dir, "part_*", "cohort.csv")))
    if not parts:
        raise SystemExit(f"No part_*/cohort.csv found in {out_dir}")
    dfs = [pd.read_csv(p) for p in parts]
    df = pd.concat(dfs, ignore_index=True)
    df = df.sort_values(["dataset", "pattern", "seed", "family", "method"]).reset_index(drop=True)
    out_csv = os.path.join(out_dir, "cohort.csv")
    df.to_csv(out_csv, index=False)

    metas = []
    for p in parts:
        mp = os.path.join(os.path.dirname(p), "meta.json")
        if os.path.exists(mp):
            metas.append(json.load(open(mp)))
    merged_meta = dict(metas[0]) if metas else {}
    merged_meta["datasets"] = sorted(df["dataset"].unique().tolist())
    merged_meta["patterns_by_dataset"] = {
        d: sorted(df[df.dataset == d]["pattern"].unique().tolist())
        for d in merged_meta["datasets"]
    }
    merged_meta["seeds"] = sorted(int(s) for s in df["seed"].unique().tolist())
    merged_meta["n_rows"] = int(len(df))
    merged_meta["merged_from"] = [os.path.basename(os.path.dirname(p)) for p in parts]
    merged_meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(merged_meta, fh, indent=2, default=str)
    print(f"Merged {len(parts)} parts -> {out_csv} ({len(df)} rows)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/main.json"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seeds", nargs="+", default=["0..19"])
    ap.add_argument("--cohort-frac", type=float, default=0.05)
    ap.add_argument("--sampler", choices=["ideal", "discrete"], default="discrete")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/raw_cohort"))
    ap.add_argument("--merge", default=None, help="Merge part_*/cohort.csv inside this directory")
    args = ap.parse_args()
    if args.merge:
        merge_parts(args.merge)
        sys.exit(0)
    cfg = json.load(open(args.config))
    ds_list = args.datasets or cfg["datasets"]
    seeds = parse_seeds(args.seeds)
    run_study(cfg, ds_list, seeds, args.out, cohort_frac=args.cohort_frac,
              sampler=args.sampler, threads=args.threads)

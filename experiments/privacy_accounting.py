"""Repeated-request privacy accounting and the hardened (discrete Gaussian) CMR sampler.
Usage: python experiments/privacy_accounting.py [--seeds 0 1 2 3 4] [--families linear]

Writes
  results/summary/accounting.csv       lifetime (eps, delta) after k requests that read the same record
  results/summary/accounting_kmax.csv  requests admitted per subject under a lifetime budget (ledger accounting)
  results/raw/discrete_sampler.csv     CMR+retrain with the ideal (numpy float) vs hardened discrete sampler
All accounting numbers are analytic (no randomness). The sampler comparison uses PUBLIC seeds
(random.Random(seed) for the discrete sampler): it evaluates the mechanism; it is not a private release."""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from recallml import accounting as AC  # noqa: E402
from recallml import data as D  # noqa: E402
from recallml import metrics as M  # noqa: E402
from recallml import models as MD  # noqa: E402
from recallml import splits as S  # noqa: E402
from recallml import synth as SY  # noqa: E402
from recallml.preprocess import Encoder  # noqa: E402

KS = [1, 2, 5, 10, 20, 50, 100]
CODE = {"medium": 2, "cluster": 4}


def accounting_tables(cfg, out):
    dl = cfg["dp"]["delta"]
    rows = []
    for eps in [cfg["dp"]["eps_per_release"]] + cfg["dp"]["ablation_eps"]:
        for k in KS:
            rows.append(dict(eps_per_release=eps, delta=dl, k=k, target_delta=dl) | AC.lifetime_epsilons(k, eps, dl, dl))
    pd.DataFrame(rows).to_csv(os.path.join(out, "accounting.csv"), index=False)
    km = []
    for el in [1.0, 4.0, 8.0]:
        for eps in [cfg["dp"]["eps_per_release"]] + cfg["dp"]["ablation_eps"]:
            km.append(dict(eps_life=el, delta_life=dl, eps_per_release=eps, rho_budget=AC.rho_for_target(el, dl),
                           rho_request=AC.cmr_request_rho(eps, dl), k_max=AC.max_requests(el, dl, eps, dl),
                           k_max_group2=AC.max_requests(el, dl, eps, dl, group_size=2)))
    pd.DataFrame(km).to_csv(os.path.join(out, "accounting_kmax.csv"), index=False)
    print(pd.DataFrame(rows)[["eps_per_release", "k", "basic_eps", "zcdp_cks_eps", "gdp_exact_eps"]].to_string())
    print(pd.DataFrame(km).to_string())


def sampler_comparison(cfg, datasets, seeds, families, out_csv):
    rows = []
    eps, dl = cfg["dp"]["eps_per_release"], cfg["dp"]["delta"]
    for dname in datasets:
        ds = D.load(dname)
        task = ds.task
        y = ds.y.astype(float)
        for seed in seeds:
            part = S.train_test_split_ids(ds.ids, seed, cfg["test_frac"])
            pool, test = part.pool, part.test
            enc = Encoder(ds.numeric, ds.categorical).fit(ds.frame.iloc[pool])
            Z = enc.transform(ds.frame)
            n_pool = len(pool)
            Fs = {"medium": S.random_forget(ds.ids, pool, int(round(cfg["forget_fracs"]["medium"] * n_pool)), seed)}
            Fc, _, _ = S.clustered_forget(ds.ids, pool, Z[pool], int(round(cfg["cluster_frac"] * n_pool)), seed,
                                          y_pool=ds.y[pool].astype(float), task=task)
            Fs["cluster"] = Fc
            for cname, F in Fs.items():
                R = S.retain_of(pool, F)
                fr = ds.frame.iloc[R].reset_index(drop=True)
                frF = ds.frame.iloc[F].reset_index(drop=True)
                art = SY.CMRArtifacts(fr, y[R], task, ds.numeric, ds.categorical, cfg["dp"]["clip_quantile"],
                                      np.random.default_rng([seed, CODE[cname], 2026]))
                ZR = art.encoder.transform(ds.frame)
                d_phi = art.phi(frF.iloc[:1], y[F][:1]).shape[1]
                reps = {}
                for samp in ["ideal", "discrete"]:
                    rng = np.random.default_rng([seed, CODE[cname], 2026, 11])
                    stF, _ = SY.strata(y[F], task, art.copula.edges)
                    t0 = time.perf_counter()
                    SY.forget_aggregates(art.phi(frF, y[F]), stF, art.copula.n_strata, art.B, eps, dl,
                                         np.random.default_rng(0), sampler=samp, dg_rng=random.Random(seed))
                    t_rel = time.perf_counter() - t0
                    t0 = time.perf_counter()
                    fS, yS = SY.cmr_replacement(art, frF, y[F], len(F), eps, dl, cfg["synth_pool_factor"],
                                                cfg["tilt_gamma"], rng, sampler=samp, dg_rng=random.Random(seed))
                    t_cmr = time.perf_counter() - t0
                    reps[samp] = (fS, yS, t_rel, t_cmr)
                for fam in families:
                    ref = MD.make_model(fam, task, seed).fit(Z[R], y[R])
                    u_ref = M.utility(task, ref.predict_score(Z[test]), y[test], "test")
                    for samp, (fS, yS, t_rel, t_cmr) in reps.items():
                        X = np.vstack([ZR[R], art.encoder.transform(fS)])
                        m = MD.make_model(fam, task, seed).fit(X, np.concatenate([y[R], yS]))
                        u = M.utility(task, m.predict_score(ZR[test]), y[test], "test")
                        key = "test_acc" if task == "binary" else "test_r2"
                        rows.append(dict(dataset=dname, task=task, family=fam, seed=seed, config=cname,
                                         n_forget=len(F), d_phi=d_phi, n_strata=art.copula.n_strata,
                                         sampler=samp, utility=u[key], utility_ref=u_ref[key],
                                         release_seconds=t_rel, cmr_seconds=t_cmr))
                print(f"[{dname}/seed{seed}] {cname} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/main.json"))
    ap.add_argument("--datasets", nargs="*", default=["adult", "creditcard", "housing"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--families", nargs="*", default=["linear"])
    ap.add_argument("--skip-sampler", action="store_true")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    MD.N_JOBS = cfg["threads"]
    out = os.path.join(ROOT, "results/summary")
    os.makedirs(out, exist_ok=True)
    accounting_tables(cfg, out)
    if not a.skip_sampler:
        df = sampler_comparison(cfg, a.datasets, a.seeds, a.families, os.path.join(ROOT, "results/raw/discrete_sampler.csv"))
        w = df.pivot_table(index=["dataset", "family", "config", "seed"], columns="sampler", values="utility")
        print((w["discrete"] - w["ideal"]).groupby(level=[0, 1, 2]).agg(["mean", "std", "count"]).to_string())


if __name__ == "__main__":
    main()

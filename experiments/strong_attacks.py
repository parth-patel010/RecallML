"""Stronger membership and difference attacks (v0.2.4).

For every (dataset, family, seed) of the main benchmark this script
  1. rebuilds the exact same split, original model, SISA ensemble and forget sets as
     run_experiments.py (same seeds), and re-derives the 8-shadow offline LiRA AUC as a
     reproduction check against results/raw/main.csv;
  2. trains K (default 64) online-LiRA shadow models: each on the non-target background
     (pool minus every forget candidate) plus a random half of the targets (forget
     candidates and test records), balanced so that every target is IN for exactly K/2;
  3. re-runs the unlearning methods (original, retrain, retrain_alt_seed, SISA, Newton /
     exact suff.-stat., warm start, fine-tune, gradient ascent, gradient difference, SCRUB,
     CMR + retrain, CMR fast) and scores each with
       - offline LiRA from the ~K/2 OUT shadows,
       - online LiRA (IN and OUT Gaussians),
       - the difference attack (model before vs after unlearning; raw and calibrated). The
         "before" model is the deployed original: the monolithic model, or the SISA ensemble
         for SISA.
Writes <out>/attacks.csv and <out>/meta.json. Usage:
    python experiments/strong_attacks.py [--datasets adult] [--seeds 0] [--shadows 64] [--out results/raw_attacks]
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))

from recallml import data as D  # noqa: E402
from recallml import mia as A  # noqa: E402
from recallml import models as MD  # noqa: E402
from recallml import splits as S  # noqa: E402
from recallml import unlearn as U  # noqa: E402
from recallml.preprocess import Encoder  # noqa: E402
from run_experiments import CONFIG_CODE, Timer, build_replacements  # noqa: E402


def run(cfg, datasets, seeds, families, out_dir, K):
    torch.set_num_threads(cfg["threads"])
    MD.N_JOBS = cfg["threads"]
    H = cfg["hyper"]["mlp"]
    os.makedirs(out_dir, exist_ok=True)
    csv = os.path.join(out_dir, "attacks.csv")
    rows = pd.read_csv(csv).to_dict("records") if os.path.exists(csv) else []   # resume
    done = {(r["dataset"], int(r["seed"]), r["family"]) for r in rows}
    meta = {"config": cfg, "shadows": K, "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "cpu_count": os.cpu_count(), "datasets": datasets, "seeds": seeds,
            "families": families, "started": time.strftime("%Y-%m-%d %H:%M:%S %z")}
    for dname in datasets:
        ds = D.load(dname)
        task = ds.task
        for seed in seeds:
            part = S.train_test_split_ids(ds.ids, seed, cfg["test_frac"])
            enc = Encoder(ds.numeric, ds.categorical).fit(ds.frame.iloc[part.pool])
            Z = enc.transform(ds.frame)
            y = ds.y.astype(float)
            pool, test = part.pool, part.test
            n_pool = len(pool)
            fcfgs = {k: S.random_forget(ds.ids, pool, int(round(v * n_pool)), seed)
                     for k, v in cfg["forget_fracs"].items()}
            Fc, anchor, radius = S.clustered_forget(ds.ids, pool, Z[pool],
                                                    int(round(cfg["cluster_frac"] * n_pool)), seed,
                                                    y_pool=ds.y[pool].astype(float), task=task)
            fcfgs["cluster"] = Fc
            sub_mask_cluster = np.sqrt(((Z[test] - anchor) ** 2).sum(1)) <= radius
            cand = np.union1d(fcfgs["large"], Fc)
            shadow_pop = np.setdiff1d(pool, cand)        # = online background (never a target)
            lira_targets = np.concatenate([cand, test])
            pos_of = {int(j): i for i, j in enumerate(lira_targets)}
            phi_T = lambda m: A.phi(task, m.predict_score(Z[lira_targets]), y[lira_targets])

            for fam in families:
                tag = f"{dname}/{fam}/seed{seed}"
                if (dname, seed, fam) in done:
                    print(f"[{tag}] already in {csv}, skipped", flush=True)
                    continue
                fac = lambda k, fam=fam, seed=seed: MD.make_model(fam, task, seed * 100 + 50 + k)
                orig = MD.make_model(fam, task, seed).fit(Z[pool], y[pool])
                sisa = MD.SISAEnsemble(fac, cfg["n_shards"]).fit(Z[pool], y[pool], ds.ids[pool])
                # (a) the benchmark's 8-shadow offline LiRA, same RNG stream (reproduction check)
                rs = np.random.default_rng([seed, 7919])
                shp = []
                for k in range(cfg["lira_shadows"]):
                    half = rs.choice(shadow_pop, size=len(shadow_pop) // 2, replace=False)
                    sm = MD.make_model(fam, task, seed * 100 + 10 + k).fit(Z[half], y[half])
                    shp.append(phi_T(sm))
                lira8 = A.OfflineLiRA(np.stack(shp))
                # (b) K online shadows
                inc = A.balanced_inclusion(K, len(lira_targets), np.random.default_rng([seed, 4242, {"linear": 1, "forest": 2, "mlp": 3}[fam]]))
                cache = os.path.join(out_dir, "shadow_cache", f"{dname}_{fam}_seed{seed}_K{K}.npz")  # gitignored
                with Timer() as t_sh:
                    if os.path.exists(cache):
                        z = np.load(cache)
                        assert (z["inc"] == inc).all()
                        sh = z["phi"]
                    else:
                        sh = []
                        for k in range(K):
                            tr = np.concatenate([shadow_pop, lira_targets[inc[k]]])
                            sm = MD.make_model(fam, task, seed * 100 + 1000 + k).fit(Z[tr], y[tr])
                            sh.append(phi_T(sm))
                        sh = np.stack(sh)
                        os.makedirs(os.path.dirname(cache), exist_ok=True)
                        np.savez_compressed(cache, phi=sh, inc=inc)
                on = A.OnlineLiRA(sh, inc)
                print(f"[{tag}] {K} online shadows {t_sh.s:.0f}s", flush=True)
                phi_orig_T = phi_T(orig)
                phi_sisa_T = phi_T(sisa)   # SISA's deployed "before" model is the ensemble, not `orig`

                for cname, F in fcfgs.items():
                    R = S.retain_of(pool, F)
                    rng = np.random.default_rng([seed, CONFIG_CODE[cname], 2026])
                    use_sub = cname == "cluster" and sub_mask_cluster.sum() >= 20
                    nm = sub_mask_cluster if use_sub else np.ones(len(test), bool)
                    idx_f = np.array([pos_of[int(j)] for j in F])
                    idx_t = np.array([pos_of[int(j)] for j in test[nm]])
                    base = dict(dataset=dname, task=task, family=fam, seed=seed, config=cname, n_forget=len(F),
                                n_nonmember=int(nm.sum()), shadows=K, shadow_seconds=t_sh.s)

                    def score(method, model, Xt_, Xf_, before=None):
                        before = phi_orig_T if before is None else before
                        pf = A.phi(task, model.predict_score(Xf_), y[F])
                        pt = A.phi(task, model.predict_score(Xt_[nm]), y[test][nm])
                        r = base | dict(method=method)
                        r |= lira8.attack(pf, idx_f, pt, idx_t)          # mia_lira_auc (reproduction)
                        r |= A.attack_metrics(on.offline(pf, idx_f), on.offline(pt, idx_t), "off64")
                        r |= A.attack_metrics(on.scores(pf, idx_f), on.scores(pt, idx_t), "on64")
                        if method != "original":
                            r |= A.difference_attack(before[idx_f], pf, before[idx_t], pt, on, idx_f, idx_t)
                        rows.append(r)

                    Xt, Xf = Z[test], Z[F]
                    XR, yR, XF, yF = Z[R], y[R], Z[F], y[F]
                    score("original", orig, Xt, Xf)
                    score("retrain", MD.make_model(fam, task, seed).fit(XR, yR), Xt, Xf)
                    score("retrain_alt_seed", MD.make_model(fam, task, seed + 9000).fit(XR, yR), Xt, Xf)
                    sis, _, _ = U.sisa_unlearn(sisa, Z[pool], y[pool], ds.ids[pool], ds.ids[F], fac)
                    score("sisa", sis, Xt, Xf, before=phi_sisa_T)
                    if fam == "linear":
                        score("newton" if task == "binary" else "exact_suffstat", U.linear_newton(orig, XR, yR, XF, yF), Xt, Xf)
                        if task == "binary":
                            score("warmstart", U.linear_warmstart(orig, XR, yR), Xt, Xf)
                    if fam == "mlp":
                        score("finetune", U.mlp_finetune(orig, XR, yR, epochs=H["ft_epochs"]), Xt, Xf)
                        score("grad_ascent", U.mlp_gradient_ascent(orig, XF, yF, epochs=H["ga_epochs"], lr=H["ga_lr"]), Xt, Xf)
                        score("grad_diff", U.mlp_gradient_difference(orig, XR, yR, XF, yF, epochs=H["gd_epochs"], alpha=H["gd_alpha"]), Xt, Xf)
                        score("scrub", U.mlp_scrub(orig, XR, yR, XF, yF, epochs=H["scrub_epochs"], max_epochs=H["scrub_max_epochs"]), Xt, Xf)
                    # CMR: same RNG consumption as run_experiments (random, copula, cmr; ablations come after)
                    reps, art = build_replacements(ds, enc, cfg, task, R, F, Z, y, rng, orig=orig, family=fam,
                                                   want=["random", "copula", "cmr"], eps_list=[])
                    fS, yS, _ = reps["cmr"]
                    ZR_all = art.encoder.transform(ds.frame)
                    m = MD.make_model(fam, task, seed).fit(np.vstack([ZR_all[R], art.encoder.transform(fS)]),
                                                           np.concatenate([yR, yS]))
                    score("rs_cmr_retrain", m, ZR_all[test], ZR_all[F])
                    XS = enc.transform(fS)
                    if fam == "linear":
                        score("rs_cmr_fast", U.linear_replace_warmstart(orig, XR, yR, XS, yS, XF, yF), Xt, Xf)
                    if fam == "mlp":
                        score("rs_cmr_fast", U.mlp_finetune(orig, np.vstack([XR, XS]), np.concatenate([yR, yS]),
                                                            epochs=H["ft_epochs"]), Xt, Xf)
                pd.DataFrame(rows).to_csv(csv, index=False)
                print(f"[{tag}] done ({len(rows)} rows)", flush=True)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)


def merge(d):
    """Concatenate per-dataset parts (parallel jobs) into one attacks.csv + meta.json."""
    import glob
    parts = sorted(glob.glob(os.path.join(d, "part_*")))
    df = pd.concat([pd.read_csv(os.path.join(p, "attacks.csv")) for p in parts], ignore_index=True)
    df.to_csv(os.path.join(d, "attacks.csv"), index=False)
    metas = {os.path.basename(p): json.load(open(os.path.join(p, "meta.json"))) for p in parts}
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(metas, fh, indent=1, default=str)
    print(f"merged {len(parts)} parts, {len(df)} rows -> {d}/attacks.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/main.json"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--shadows", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/raw_attacks"))
    ap.add_argument("--threads", type=int, help="override config threads (torch / forest n_jobs)")
    ap.add_argument("--merge", metavar="DIR", help="concatenate DIR/part_*/attacks.csv into DIR/attacks.csv and exit")
    a = ap.parse_args()
    if a.merge:
        merge(a.merge)
        sys.exit(0)
    cfg = json.load(open(a.config))
    if a.threads:
        cfg["threads"] = a.threads
    run(cfg, a.datasets or cfg["datasets"], a.seeds if a.seeds is not None else cfg["seeds"],
        a.families or cfg["families"], a.out, a.shadows)

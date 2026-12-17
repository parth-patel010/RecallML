"""Main RecallML tabular benchmark. Usage:
    python experiments/run_experiments.py --config configs/main.json [--datasets adult] [--seeds 0]
Writes <out>/main.csv, <out>/synth_privacy.csv, <out>/meta.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sklearn  # noqa: E402
import scipy  # noqa: E402

from recallml import data as D  # noqa: E402
from recallml import metrics as M  # noqa: E402
from recallml import mia as A  # noqa: E402
from recallml import models as MD  # noqa: E402
from recallml import splits as S  # noqa: E402
from recallml import synth as SY  # noqa: E402
from recallml import unlearn as U  # noqa: E402
from recallml.preprocess import Encoder  # noqa: E402

CONFIG_CODE = {"small": 1, "medium": 2, "large": 3, "cluster": 4}


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.s = time.perf_counter() - self.t


def evaluate(task, model, ctx, ref_scores=None):
    """All metrics for one model in one forget configuration."""
    out = {}
    st = model.predict_score(ctx["Xt"])
    sf = model.predict_score(ctx["Xf"])
    sr = model.predict_score(ctx["Xr_eval"])
    out |= M.utility(task, st, ctx["yt"], "test")
    out |= M.utility(task, sf, ctx["yf"], "forget")
    out |= M.utility(task, sr, ctx["yr_eval"], "retain")
    out |= M.calibration(task, st, ctx["yt"])
    if ctx["sub_mask"] is not None and ctx["sub_mask"].sum() > 0:
        sm = ctx["sub_mask"]
        u = M.utility(task, st[sm], ctx["yt"][sm], "sub")
        out |= {k: v for k, v in u.items() if not k.endswith("_f1")}
    nm = ctx["nonmember_mask"]
    out |= A.loss_attack(task, sf, ctx["yf"], st[nm], ctx["yt"][nm])
    lira = ctx["lira"]
    out |= lira.attack(A.phi(task, sf, ctx["yf"]), ctx["lira_idx_f"],
                       A.phi(task, st[nm], ctx["yt"][nm]), ctx["lira_idx_t"][nm])
    ref_scores = ref_scores or {"test": st, "forget": sf}
    out |= M.reference_distance(task, st, ref_scores["test"], "test", ctx["y_scale"])
    out |= M.reference_distance(task, sf, ref_scores["forget"], "forget", ctx["y_scale"])
    return out, {"test": st, "forget": sf}


phi_matrix = SY.phi_matrix


def linear_grads(orig, task):
    def G(X_, y_):
        r = orig.predict_score(X_) - y_
        return orig._aug(X_) * (r if task == "binary" else 2 * r)[:, None]
    return G


def build_replacements(ds, enc, cfg, task, R_idx, F_idx, Z, y, rng, orig=None, family=None,
                       want=("random", "copula", "cmr"), eps_list=None, sampler="ideal", dg_seed=0):
    """Return (dict name -> (frame_S, y_S, seconds), CMRArtifacts).

    Replacement records are returned in RAW feature space; the caller encodes them with
    whichever encoder the downstream model uses. Generators and every preprocessing
    artefact of the CMR formal path (encoder, target scaling, strata, copula, clip bound B)
    are fit on RETAIN rows only (SY.CMRArtifacts); the forget set enters CMR only through
    the (DP) aggregates in SY.cmr_replacement, or via its gradient sum in the explicitly
    leaky 'gradmatch' ablation (which uses the pool encoder `enc` and the original model).

    sampler="discrete" runs every DP variant on the hardened path (integer grid + exact discrete
    Gaussian). Its noise comes from random.Random(dg_seed + variant index), a PUBLIC seed: the run
    evaluates the hardened mechanism reproducibly; it is not a private release. The numpy stream
    `rng` is then used for post-processing only, so later draws on `rng` (other variants, the
    gradmatch ablation) differ from the ideal-sampler run."""
    n_f = len(F_idx)
    fr = ds.frame.iloc[R_idx].reset_index(drop=True)
    yR = y[R_idx]
    out = {}
    if "random" in want:
        with Timer() as t:
            g = SY.RandomGenerator().fit(fr, yR, task, ds.numeric, ds.categorical, rng)
            f_s, y_s = g.sample(n_f, rng)
        out["random"] = (f_s, np.asarray(y_s, float), t.s)
    with Timer() as t_fit:
        art = SY.CMRArtifacts(fr, yR, task, ds.numeric, ds.categorical, cfg["dp"]["clip_quantile"], rng)
    cop = art.copula
    if "copula" in want:
        with Timer() as t:
            f_s, y_s = cop.sample(n_f, rng)
        out["copula"] = (f_s, np.asarray(y_s, float), t.s + t_fit.s)
    frF = ds.frame.iloc[F_idx].reset_index(drop=True)
    variants = []
    if "cmr" in want:
        variants.append(("cmr", cfg["dp"]["eps_per_release"]))
    for e in (eps_list or []):
        variants.append((f"cmr_eps{e:g}", e) if e is not None else ("cmr_nodp", None))
    for vi, (name, eps) in enumerate(variants):
        kw = {} if sampler == "ideal" else dict(sampler=sampler, dg_rng=random.Random(dg_seed + vi))
        with Timer() as t:
            f_s, y_s = SY.cmr_replacement(art, frF, y[F_idx], n_f, eps, cfg["dp"]["delta"],
                                          cfg["synth_pool_factor"], cfg["tilt_gamma"], rng, **kw)
        out[name] = (f_s, y_s, t.s + t_fit.s)
    if "gradmatch" in want and orig is not None:
        with Timer() as t:
            stF, _ = SY.strata(y[F_idx], task, cop.edges)
            counts = np.bincount(stF, minlength=cop.n_strata)
            G = orig.last_layer_grads if family == "mlp" else linear_grads(orig, task)
            frames, ys = [], []
            for s in range(cop.n_strata):
                k = int(counts[s])
                if k == 0 or s not in cop.per:
                    continue
                m = max(500, cfg["synth_pool_factor"] * k)
                f_p, y_p = cop.sample(m, rng, stratum=s)
                Zp = enc.transform(f_p)
                yp = np.asarray(y_p, float)
                msk = stF == s
                gF = G(Z[F_idx][msk], y[F_idx][msk]).sum(0)
                pick = SY.greedy_gradient_match(G(Zp, yp), gF, k)
                frames.append(f_p.iloc[pick].reset_index(drop=True))
                ys.append(yp[pick])
        out["gradmatch"] = (pd.concat(frames, ignore_index=True), np.concatenate(ys), t.s + t_fit.s)
    return out, art


def run(cfg, datasets, seeds, out_dir, sampler="ideal"):
    torch.set_num_threads(cfg["threads"])
    MD.N_JOBS = cfg["threads"]
    H = cfg["hyper"]["mlp"]
    rows, prow = [], []
    os.makedirs(out_dir, exist_ok=True)
    main_csv = os.path.join(out_dir, "main.csv")
    priv_csv = os.path.join(out_dir, "synth_privacy.csv")
    meta = {"config": cfg, "python": platform.python_version(), "numpy": np.__version__,
            "torch": torch.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "platform": platform.platform(), "cpu_count": os.cpu_count(),
            "datasets": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S %z"), "sampler": sampler}

    for dname in datasets:
        ds = D.load(dname)
        task = ds.task
        meta["datasets"][dname] = {"n": int(len(ds.y)), "notes": ds.notes}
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
            shadow_pop = np.setdiff1d(pool, cand)
            lira_targets = np.concatenate([cand, test])
            pos_of = {int(j): i for i, j in enumerate(lira_targets)}
            y_scale = float(np.std(y[test])) if task == "regression" else 1.0

            for fam in cfg["families"]:
                tag = f"{dname}/{fam}/seed{seed}"
                fac = lambda k, fam=fam, seed=seed: MD.make_model(fam, task, seed * 100 + 50 + k)
                with Timer() as t_orig:
                    orig = MD.make_model(fam, task, seed).fit(Z[pool], y[pool])
                with Timer() as t_sisa:
                    sisa = MD.SISAEnsemble(fac, cfg["n_shards"]).fit(Z[pool], y[pool], ds.ids[pool])
                rs = np.random.default_rng([seed, 7919])
                shp = []
                with Timer() as t_sh:
                    for k in range(cfg["lira_shadows"]):
                        half = rs.choice(shadow_pop, size=len(shadow_pop) // 2, replace=False)
                        sm = MD.make_model(fam, task, seed * 100 + 10 + k).fit(Z[half], y[half])
                        shp.append(A.phi(task, sm.predict_score(Z[lira_targets]), y[lira_targets]))
                lira = A.OfflineLiRA(np.stack(shp))
                print(f"[{tag}] orig {t_orig.s:.1f}s sisa {t_sisa.s:.1f}s shadows {t_sh.s:.1f}s", flush=True)

                for cname, F in fcfgs.items():
                    R = S.retain_of(pool, F)
                    rng = np.random.default_rng([seed, CONFIG_CODE[cname], 2026])
                    r_eval = R[np.random.default_rng(seed).permutation(len(R))[:cfg["retain_eval_n"]]]
                    ctx = dict(Xt=Z[test], yt=y[test], Xf=Z[F], yf=y[F], Xr_eval=Z[r_eval], yr_eval=y[r_eval],
                               sub_mask=sub_mask_cluster if cname == "cluster" else None, lira=lira,
                               lira_idx_f=np.array([pos_of[int(j)] for j in F]),
                               lira_idx_t=np.array([pos_of[int(j)] for j in test]), y_scale=y_scale)
                    use_sub = cname == "cluster" and sub_mask_cluster.sum() >= 20
                    ctx["nonmember_mask"] = sub_mask_cluster if use_sub else np.ones(len(test), bool)
                    base = dict(dataset=dname, task=task, family=fam, seed=seed, config=cname, n_forget=len(F),
                                n_pool=n_pool, n_test=len(test),
                                forget_pos_rate=float(y[F].mean()) if task == "binary" else np.nan,
                                n_sub=int(ctx["sub_mask"].sum()) if ctx["sub_mask"] is not None else 0,
                                n_nonmember=int(ctx["nonmember_mask"].sum()),
                                cohort_pos_rate_test=float(y[test][sub_mask_cluster].mean()) if (cname == "cluster" and task == "binary" and sub_mask_cluster.any()) else np.nan)
                    with Timer() as t_ref:
                        ref = MD.make_model(fam, task, seed).fit(Z[R], y[R])
                    _, ref_scores = evaluate(task, ref, ctx)
                    t_retrain = t_ref.s

                    def record(method, model, secs, group="main", extra=None):
                        met = evaluate(task, model, ctx, ref_scores)[0]
                        r = base | dict(method=method, group=group, seconds=secs, retrain_seconds=t_retrain,
                                        speedup=(t_retrain / secs) if secs > 0 else np.nan) | met
                        rows.append(r | (extra or {}))

                    record("original", orig, 0.0, group="baseline", extra={"train_seconds": t_orig.s})
                    record("retrain", ref, t_retrain, group="baseline")
                    with Timer() as t:
                        alt = MD.make_model(fam, task, seed + 9000).fit(Z[R], y[R])
                    record("retrain_alt_seed", alt, t.s, group="floor")
                    with Timer() as t:
                        sis, n_aff, shard_secs = U.sisa_unlearn(sisa, Z[pool], y[pool], ds.ids[pool], ds.ids[F], fac)
                    record("sisa", sis, t.s, extra={"sisa_shards_retrained": n_aff,
                                                    "sisa_single_shard_seconds": float(np.mean(shard_secs))})
                    XR, yR, XF, yF = Z[R], y[R], Z[F], y[F]
                    if fam == "linear":
                        with Timer() as t:
                            m = U.linear_newton(orig, XR, yR, XF, yF)
                        record("newton" if task == "binary" else "exact_suffstat", m, t.s)
                        if task == "binary":
                            with Timer() as t:
                                m = U.linear_warmstart(orig, XR, yR)
                            record("warmstart", m, t.s)
                    if fam == "mlp":
                        with Timer() as t:
                            m = U.mlp_finetune(orig, XR, yR, epochs=H["ft_epochs"])
                        record("finetune", m, t.s)
                        with Timer() as t:
                            m = U.mlp_gradient_ascent(orig, XF, yF, epochs=H["ga_epochs"], lr=H["ga_lr"])
                        record("grad_ascent", m, t.s)
                        with Timer() as t:
                            m = U.mlp_gradient_difference(orig, XR, yR, XF, yF, epochs=H["gd_epochs"], alpha=H["gd_alpha"])
                        record("grad_diff", m, t.s)
                        with Timer() as t:
                            m = U.mlp_scrub(orig, XR, yR, XF, yF, epochs=H["scrub_epochs"], max_epochs=H["scrub_max_epochs"])
                        record("scrub", m, t.s)
                    # ---------- RecallSynth
                    abl = cname in cfg["ablation_configs"] and fam in ("linear", "mlp")
                    want = ["random", "copula", "cmr"] + (["gradmatch"] if abl else [])
                    eps_list = ([None] + cfg["dp"]["ablation_eps"]) if abl else []
                    reps, art = build_replacements(ds, enc, cfg, task, R, F, Z, y, rng, orig=orig, family=fam,
                                                   want=want, eps_list=eps_list, sampler=sampler,
                                                   dg_seed=1_000_000 * seed + 10_000 * CONFIG_CODE[cname] + 100 * cfg["families"].index(fam))
                    # F-independent (retain-only) encoder used by every RecallSynth *retrain* model, so
                    # that CMR+retrain's whole pipeline depends on F only through the DP releases.
                    enc_R = art.encoder
                    ZR_all = enc_R.transform(ds.frame)
                    ctx_R = ctx | dict(Xt=ZR_all[test], Xf=ZR_all[F], Xr_eval=ZR_all[r_eval])
                    XR_R = ZR_all[R]
                    with Timer() as t:
                        m = MD.make_model(fam, task, seed).fit(XR_R, yR)
                    met = evaluate(task, m, ctx_R, ref_scores)[0]
                    rows.append(base | dict(method="retrain_indep_enc", group="floor", seconds=t.s,
                                            retrain_seconds=t_retrain,
                                            speedup=(t_retrain / t.s) if t.s > 0 else np.nan) | met)
                    for sname, (fS, yS, gsec) in reps.items():
                        XS = enc.transform(fS)            # pool encoder: fast variants + privacy audit
                        if cname == "cluster":
                            Zref = Z[test][sub_mask_cluster]
                        else:
                            Zref = Z[test][np.random.default_rng(seed).permutation(len(test))[:len(F)]]
                        if len(Zref) > 0:
                            pr = SY.privacy_report(XS, Z[R], Z[F], Zref)
                            prow.append(dict(dataset=dname, seed=seed, config=cname, family=fam,
                                             generator=sname, n=len(XS)) | pr)
                        XRS, yRS = np.vstack([XR, XS]), np.concatenate([yR, yS])
                        if sname in ("random", "copula", "cmr"):
                            XRS_R = np.vstack([XR_R, enc_R.transform(fS)])
                            with Timer() as t:
                                m = MD.make_model(fam, task, seed).fit(XRS_R, yRS)
                            met = evaluate(task, m, ctx_R, ref_scores)[0]
                            secs = t.s + gsec
                            rows.append(base | dict(method=f"rs_{sname}_retrain", group="recallsynth", seconds=secs,
                                                    retrain_seconds=t_retrain,
                                                    speedup=(t_retrain / secs) if secs > 0 else np.nan) | met)
                        grp = "recallsynth" if sname == "cmr" else "ablation"
                        if fam == "linear" and (sname == "cmr" or abl):
                            with Timer() as t:
                                m = U.linear_replace_warmstart(orig, XR, yR, XS, yS, XF, yF)
                            record(f"rs_{sname}_fast", m, t.s + gsec, group=grp)
                        if fam == "mlp" and (sname == "cmr" or abl):
                            with Timer() as t:
                                m = U.mlp_finetune(orig, XRS, yRS, epochs=H["ft_epochs"])
                            record(f"rs_{sname}_fast", m, t.s + gsec, group=grp)
                    print(f"[{tag}] {cname:7s} |F|={len(F):5d} retrain {t_retrain:.2f}s", flush=True)
                pd.DataFrame(rows).to_csv(main_csv, index=False)
                pd.DataFrame(prow).to_csv(priv_csv, index=False)
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(ROOT, "configs/main.json"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--families", nargs="*")
    ap.add_argument("--out", default=os.path.join(ROOT, "results/raw"))
    ap.add_argument("--sampler", default="ideal", choices=["ideal", "discrete"],
                    help="CMR noise: numpy float Gaussian (default, paper's main tables) or the hardened discrete path")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    if a.families:
        cfg["families"] = a.families
    run(cfg, a.datasets or cfg["datasets"], a.seeds if a.seeds is not None else cfg["seeds"], a.out, a.sampler)

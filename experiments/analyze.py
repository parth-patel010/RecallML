"""Aggregate raw results into summary CSVs, LaTeX tables, numeric macros and figures.

Every number that appears in the paper is produced here from results/raw/*.csv.
Usage: python experiments/analyze.py [--raw results/raw]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_DIR = os.path.join(ROOT, "paper/generated")
sys.path.insert(0, ROOT)

NAMES = {
    "original": "Original (no unlearning)", "retrain": "Full retrain (reference)",
    "retrain_alt_seed": "Retrain, other seed (noise floor)",
    "retrain_indep_enc": "Retrain, retain-only encoder", "sisa": "SISA (5 shards)",
    "newton": "Newton removal", "exact_suffstat": "Exact suff.-stat. removal", "warmstart": "Warm-start retain",
    "finetune": "Retain fine-tune", "grad_ascent": "Gradient ascent", "grad_diff": "Gradient difference",
    "scrub": "SCRUB-style", "rs_random_retrain": "RS-Random + retrain", "rs_copula_retrain": "RS-Copula + retrain",
    "rs_cmr_retrain": "\\textbf{CMR} + retrain", "rs_cmr_fast": "\\textbf{CMR} fast",
    "rs_random_fast": "Random repl. fast", "rs_copula_fast": "Copula repl. (no tilt) fast",
    "rs_cmr_nodp_fast": "CMR fast, exact aggregates (no DP)", "rs_cmr_eps0.25_fast": "CMR fast, $\\varepsilon{=}0.25$",
    "rs_cmr_eps4_fast": "CMR fast, $\\varepsilon{=}4$", "rs_gradmatch_fast": "Gradient-matched repl. fast (leaky)",
}
ORDER = list(NAMES)
FAM = {"linear": "Linear (LR/Ridge)", "forest": "Random forest", "mlp": "MLP"}
DS = {"adult": "Adult", "creditcard": "Credit-Card Fraud", "housing": "California Housing"}
CFG = {"small": "0.5\\%", "medium": "2\\%", "large": "10\\%", "cluster": "cohort 2\\%"}
MAIN_METHODS = ["original", "retrain_alt_seed", "retrain_indep_enc", "sisa", "newton", "exact_suffstat", "warmstart", "finetune",
                "grad_ascent", "grad_diff", "scrub", "rs_random_retrain", "rs_copula_retrain", "rs_cmr_retrain",
                "rs_cmr_fast"]


def ci95(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2:
        return (float(np.mean(x)) if n else np.nan), np.nan, n
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return float(x.mean()), float(h), n


def add_paired(df):
    """Per-seed paired differences against the retrain reference of the same cell."""
    key = ["dataset", "family", "seed", "config"]
    ref = df[df.method == "retrain"].set_index(key)
    df = df.copy()
    df["util"] = np.where(df.task == "binary", df.test_acc * 100, df.test_r2 * 100)
    ref_util = np.where(ref.task == "binary", ref.test_acc * 100, ref.test_r2 * 100)
    ref = ref.assign(util=ref_util)
    j = df.join(ref[["util", "mia_lira_auc", "mia_loss_auc", "test_f1", "sub_acc", "sub_rmse", "test_ece"]],
                on=key, rsuffix="_ref")
    df["d_util"] = j["util"] - j["util_ref"]                      # method - reference (pp)
    df["d_f1"] = (j["test_f1"] - j["test_f1_ref"]) * 100
    df["d_lira"] = j["mia_lira_auc"] - j["mia_lira_auc_ref"]
    df["d_loss"] = j["mia_loss_auc"] - j["mia_loss_auc_ref"]
    df["d_ece"] = j["test_ece"] - j["test_ece_ref"]
    df["d_sub_acc"] = (j["sub_acc"] - j["sub_acc_ref"]) * 100
    df["d_sub_rmse"] = j["sub_rmse"] - j["sub_rmse_ref"]
    df["log_speedup"] = np.log(df["speedup"])
    return df


def summarize(df):
    rows = []
    g = df.groupby(["dataset", "family", "config", "method"], sort=False)
    for (d, f, c, m), x in g:
        r = dict(dataset=d, family=f, config=c, method=m, n_seeds=x.seed.nunique(), group=x.group.iloc[0])
        for col in ["d_util", "d_f1", "d_lira", "d_loss", "d_ece", "d_sub_acc", "d_sub_rmse", "util", "test_acc",
                    "test_f1", "test_r2", "test_rmse", "forget_acc", "forget_rmse", "retain_acc", "test_ece",
                    "test_brier", "mia_lira_auc", "mia_loss_auc", "mia_lira_tpr05", "test_agree_ref",
                    "test_absdiff_ref", "forget_absdiff_ref", "forget_agree_ref", "sub_acc", "sub_rmse",
                    "seconds", "log_speedup", "sisa_shards_retrained", "sisa_single_shard_seconds", "retrain_seconds"]:
            if col in x:
                mu, h, n = ci95(x[col])
                r[col] = mu
                r[col + "_ci"] = h
        r["speedup_gm"] = float(np.exp(x["log_speedup"].mean())) if x["log_speedup"].notna().any() else np.nan
        r["speedup_min"] = float(x["speedup"].min())
        rows.append(r)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- gates
UTIL_PP, SPEED, LIRA_TOL = 1.0, 2.0, 0.05


def gate_cells(S):
    s = S[~S.method.isin(["original", "retrain"])].copy()
    s["g_util"] = (-(s.d_util) + s.d_util_ci.fillna(np.inf)) <= UTIL_PP        # upper CI of (ref - method) <= 1pp
    s["g_speed"] = s.speedup_gm >= SPEED
    s["g_forget"] = (s.d_lira.abs() + s.d_lira_ci.fillna(np.inf)) <= LIRA_TOL
    s["g_all"] = s.g_util & s.g_speed & s.g_forget
    return s


def fmt(mu, h=None, nd=2, sign=False):
    if mu is None or not np.isfinite(mu):
        return "--"
    s = f"{mu:+.{nd}f}" if sign else f"{mu:.{nd}f}"
    if h is not None and np.isfinite(h):
        s += f"{{\\scriptsize$\\pm${h:.{nd}f}}}"
    return s


def write(path, text):
    with open(path, "w") as fh:
        fh.write(text)


def table_main(S, dataset, out):
    """Per-dataset results table (random forget 2%) for all families."""
    lines = ["\\begin{tabular}{llrrrrrr}", "\\toprule",
             "Family & Method & $\\Delta$Util (pp) & $\\Delta$F1 (pp) & ECE & LiRA AUC & $\\Delta$LiRA & Speed-up \\\\",
             "\\midrule"]
    if dataset == "housing":
        lines[2] = "Family & Method & $\\Delta R^2$ (pts) & -- & -- & LiRA AUC & $\\Delta$LiRA & Speed-up \\\\"
    for fam in ["linear", "forest", "mlp"]:
        sub = S[(S.dataset == dataset) & (S.family == fam) & (S.config == "medium")]
        first = True
        for m in ["retrain"] + MAIN_METHODS:
            r = sub[sub.method == m]
            if r.empty:
                continue
            r = r.iloc[0]
            fam_cell = FAM[fam] if first else ""
            first = False
            sp = "1.00 (ref)" if m == "retrain" else ("--" if m == "original" else f"{r.speedup_gm:.2f}$\\times$")
            f1 = "--" if dataset == "housing" else fmt(r.d_f1, r.d_f1_ci, 1, True)
            ece_ = "--" if dataset == "housing" else fmt(r.test_ece, None, 3)
            lines.append(f"{fam_cell} & {NAMES[m]} & {fmt(r.d_util, r.d_util_ci, 2, True)} & {f1} & {ece_} & "
                         f"{fmt(r.mia_lira_auc, r.mia_lira_auc_ci, 3)} & {fmt(r.d_lira, r.d_lira_ci, 3, True)} & {sp} \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    write(out, "\n".join(lines) + "\n")


def table_gates(G, out):
    meths = [m for m in ORDER if m in set(G.method) and not m.startswith("rs_") and m != "retrain_indep_enc"
             or m in ("rs_cmr_retrain", "rs_cmr_fast", "rs_copula_retrain", "rs_random_retrain")]
    meths = [m for m in ORDER if m in meths and m not in ("original", "retrain")]
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Family & Method & G2 utility $\\le$1pp & G3 speed $\\ge$2$\\times$ & Forgetting: LiRA $\\pm$0.05 (ours) & All three \\\\",
             "\\midrule"]
    for fam in ["linear", "forest", "mlp"]:
        first = True
        for m in meths:
            x = G[(G.family == fam) & (G.method == m) & (G.config.isin(["small", "medium", "large", "cluster"]))]
            if x.empty:
                continue
            n = len(x)
            cells = [f"{int(x[c].sum())}/{n}" for c in ["g_util", "g_speed", "g_forget", "g_all"]]
            lines.append(f"{FAM[fam] if first else ''} & {NAMES[m]} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    write(out, "\n".join(lines) + "\n")


def table_cohort(S, out):
    meths = ["original", "retrain", "retrain_alt_seed", "sisa", "finetune", "rs_copula_retrain", "rs_cmr_retrain", "rs_cmr_fast"]
    lines = ["\\begin{tabular}{lllrrrr}", "\\toprule",
             "Dataset & Family & Method & Cohort util. & $\\Delta$ vs retrain & LiRA AUC & Loss-MIA AUC \\\\", "\\midrule"]
    for d in ["adult", "creditcard", "housing"]:
        for fam in ["linear", "forest", "mlp"]:
            sub = S[(S.dataset == d) & (S.family == fam) & (S.config == "cluster")]
            first = True
            for m in meths:
                r = sub[sub.method == m]
                if r.empty:
                    continue
                r = r.iloc[0]
                if d == "housing":
                    u, du = fmt(r.sub_rmse, r.sub_rmse_ci, 3), fmt(r.d_sub_rmse, r.d_sub_rmse_ci, 3, True)
                else:
                    u, du = fmt(100 * r.sub_acc, 100 * r.sub_acc_ci, 1), fmt(r.d_sub_acc, r.d_sub_acc_ci, 1, True)
                lines.append(f"{DS[d] if (first and fam == 'linear') else ''} & {FAM[fam] if first else ''} & {NAMES[m]} & {u} & {du} & "
                             f"{fmt(r.mia_lira_auc, r.mia_lira_auc_ci, 3)} & {fmt(r.mia_loss_auc, r.mia_loss_auc_ci, 3)} \\\\")
                first = False
            lines.append("\\addlinespace[2pt]")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    write(out, "\n".join(lines) + "\n")


def table_ablation(S, out):
    meths = ["finetune", "rs_random_fast", "rs_copula_fast", "rs_cmr_fast", "rs_cmr_nodp_fast", "rs_cmr_eps0.25_fast",
             "rs_cmr_eps4_fast", "rs_gradmatch_fast", "rs_cmr_retrain"]
    lines = ["\\begin{tabular}{llrrrrr}", "\\toprule",
             "Dataset & Variant (MLP) & $\\Delta$Util (2\\% rand.) & $\\Delta$LiRA (2\\% rand.) & Cohort $\\Delta$ vs retrain & Cohort $\\Delta$LiRA & Cohort speed-up \\\\",
             "\\midrule"]
    for d in ["adult", "creditcard", "housing"]:
        first = True
        for m in meths:
            a = S[(S.dataset == d) & (S.family == "mlp") & (S.config == "medium") & (S.method == m)]
            b = S[(S.dataset == d) & (S.family == "mlp") & (S.config == "cluster") & (S.method == m)]
            if a.empty or b.empty:
                continue
            a, b = a.iloc[0], b.iloc[0]
            cu = fmt(b.d_sub_rmse, b.d_sub_rmse_ci, 3, True) if d == "housing" else fmt(b.d_sub_acc, b.d_sub_acc_ci, 1, True)
            lines.append(f"{DS[d] if first else ''} & {NAMES[m]} & {fmt(a.d_util, a.d_util_ci, 2, True)} & "
                         f"{fmt(a.d_lira, a.d_lira_ci, 3, True)} & {cu} & {fmt(b.d_lira, b.d_lira_ci, 3, True)} & {b.speedup_gm:.2f}$\\times$ \\\\")
            first = False
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines.append("\\end{tabular}")
    write(out, "\n".join(lines) + "\n")


def table_privacy(P, out):
    P = P[P.family == "linear"]
    if P.empty:
        return
    gens = ["random", "copula", "cmr", "cmr_nodp", "gradmatch"]
    lab = {"random": "Random", "copula": "Copula (no tilt)", "cmr": "CMR ($\\varepsilon{=}1{+}1$)",
           "cmr_nodp": "CMR, exact aggregates", "gradmatch": "Gradient-matched (leaky)"}
    lines = ["\\begin{tabular}{lllrrr}", "\\toprule",
             "Dataset & Forget set & Generator & Closer-to-forget rate & Median DCR to $F$ & Exact copies of $F$ \\\\", "\\midrule"]
    for d in ["adult", "creditcard", "housing"]:
        for c in ["medium", "cluster"]:
            x = P[(P.dataset == d) & (P.config == c)]
            if x.empty:
                continue
            ho = x.groupby("seed").first()
            lines.append(f"{DS[d]} & {CFG[c]} & held-out real records & {fmt(*ci95(ho.heldout_closer_to_forget)[:2], 3)} & "
                         f"{fmt(*ci95(ho.heldout_median_dcr_forget)[:2], 2)} & {int(ho.heldout_exact_forget_copies.sum())} \\\\")
            for gname in gens:
                y = x[x.generator == gname]
                if y.empty:
                    continue
                lines.append(f" & & {lab[gname]} & {fmt(*ci95(y.synth_closer_to_forget)[:2], 3)} & "
                             f"{fmt(*ci95(y.synth_median_dcr_forget)[:2], 2)} & {int(y.synth_exact_forget_copies.sum())} \\\\")
            lines.append("\\addlinespace[2pt]")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    write(out, "\n".join(lines) + "\n")


def table_datasets(meta, df, out):
    lines = ["\\begin{tabular}{lllrrrr}", "\\toprule",
             "Dataset & Task & Source & Rows used & Pool & Test & $|F|$ (0.5/2/10\\%, cohort) \\\\", "\\midrule"]
    src = {"adult": "UCI (Becker \\& Kohavi)", "creditcard": "ULB via OpenML 1597", "housing": "StatLib via OpenML 537"}
    for d in ["adult", "creditcard", "housing"]:
        x = df[df.dataset == d]
        if x.empty:
            continue
        sizes = "/".join(str(int(x[x.config == c].n_forget.iloc[0])) for c in ["small", "medium", "large", "cluster"])
        lines.append(f"{DS[d]} & {x.task.iloc[0]} & {src[d]} & {meta['datasets'][d]['n']:,} & {int(x.n_pool.iloc[0]):,} & "
                     f"{int(x.n_test.iloc[0]):,} & {sizes} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(out, "\n".join(lines).replace(",", "{,}") + "\n")


# ----------------------------------------------------------------------------- macros
def macro_name(*parts):
    s = "".join(p.capitalize() for p in parts)
    for a, b in {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven",
                 "8": "Eight", "9": "Nine", "_": "", ".": "", "-": ""}.items():
        s = s.replace(a, b)
    return "\\R" + s


def macros(S, G, df, meta, P):
    mac = {}

    def put(name, val):
        mac[name] = val

    def get(d, f, c, m):
        r = S[(S.dataset == d) & (S.family == f) & (S.config == c) & (S.method == m)]
        return r.iloc[0] if len(r) else None

    put(macro_name("nseeds"), str(df.seed.nunique()))
    put(macro_name("nruns"), f"{len(df):,}".replace(",", "{,}"))
    put(macro_name("ncells"), str(len(df.groupby(['dataset', 'family', 'config']))))
    for d in ["adult", "creditcard", "housing"]:
        for f in ["linear", "forest", "mlp"]:
            for c in ["small", "medium", "large", "cluster"]:
                for m in set(S.method):
                    r = get(d, f, c, m)
                    if r is None:
                        continue
                    k = (d, f, c, m)
                    put(macro_name(*k, "lira"), fmt(r.mia_lira_auc, None, 3))
                    put(macro_name(*k, "lirad"), fmt(r.d_lira, None, 3, True))
                    put(macro_name(*k, "lirac"), fmt(r.d_lira_ci, None, 3))
                    put(macro_name(*k, "util"), fmt(r.util, None, 2))
                    put(macro_name(*k, "dutil"), fmt(r.d_util, None, 2, True))
                    put(macro_name(*k, "dutilci"), fmt(r.d_util_ci, None, 2))
                    put(macro_name(*k, "speed"), fmt(r.speedup_gm, None, 1))
                    put(macro_name(*k, "agree"), fmt(100 * r.test_agree_ref, None, 1) if np.isfinite(r.test_agree_ref) else "--")
                    put(macro_name(*k, "forgetacc"), fmt(100 * r.forget_acc, None, 1) if np.isfinite(r.forget_acc) else "--")
                    if c == "cluster":
                        if d == "housing":
                            put(macro_name(*k, "sub"), fmt(r.sub_rmse, None, 3))
                            put(macro_name(*k, "dsub"), fmt(r.d_sub_rmse, None, 3, True))
                            put(macro_name(*k, "dsubci"), fmt(r.d_sub_rmse_ci, None, 3))
                        else:
                            put(macro_name(*k, "sub"), fmt(100 * r.sub_acc, None, 1))
                            put(macro_name(*k, "dsub"), fmt(r.d_sub_acc, None, 1, True))
                            put(macro_name(*k, "dsubci"), fmt(r.d_sub_acc_ci, None, 1))
    # gate counts
    for f in ["linear", "forest", "mlp"]:
        for m in set(G.method):
            x = G[(G.family == f) & (G.method == m)]
            if x.empty:
                continue
            for gname in ["g_util", "g_speed", "g_forget", "g_all"]:
                put(macro_name(f, m, gname), f"{int(x[gname].sum())}/{len(x)}")
    # overall gate-1 pass: any method passing all three in >= 75% of cells per family
    best = G.groupby(["family", "method"]).g_all.mean().reset_index()
    for f in ["linear", "forest", "mlp"]:
        b = best[best.family == f].sort_values("g_all", ascending=False)
        if len(b):
            put(macro_name(f, "bestgatemethod"), NAMES[b.iloc[0].method])
            put(macro_name(f, "bestgatefrac"), f"{100 * b.iloc[0].g_all:.0f}")
    # SISA shards retrained
    s = df[df.method == "sisa"]
    put(macro_name("sisa", "minshards"), str(int(s.sisa_shards_retrained.min())))
    put(macro_name("sisa", "meanshardsmedium"), f"{s[s.config == 'medium'].sisa_shards_retrained.mean():.1f}")
    if P is not None and len(P):
        p = P[P.family == "linear"]
        put(macro_name("priv", "copies"), str(int(p[p.generator.isin(["random", "copula", "cmr"])].synth_exact_forget_copies.sum())))
    # paired cohort comparisons: CMR+retrain minus RS-Copula+retrain (isolates the tilt), and vs retrain
    key = ["dataset", "family", "seed"]
    cl = df[df.config == "cluster"].copy()
    cl["subu"] = np.where(cl.task == "binary", 100 * cl.sub_acc, -cl.sub_rmse)   # higher is better
    piv = cl.pivot_table(index=key, columns="method", values="subu")
    nsig_pos = {m: 0 for m in ["rs_cmr_retrain", "rs_copula_retrain", "rs_cmr_fast"]}
    nsig_neg = dict(nsig_pos)
    ncell = 0
    for (d, f), x in piv.groupby(level=[0, 1]):
        ncell += 1
        mu, h, _ = ci95(x["rs_cmr_retrain"] - x["rs_copula_retrain"])
        nd = 3 if d == "housing" else 1
        put(macro_name(d, f, "cmrvscopula"), fmt(mu, None, nd, True))
        put(macro_name(d, f, "cmrvscopulaci"), fmt(h, None, nd))
        for m in nsig_pos:
            if m not in x:
                continue
            mu, h, _ = ci95(x[m] - x["retrain"])
            nsig_pos[m] += int(mu - h > 0)
            nsig_neg[m] += int(mu + h < 0)
    put(macro_name("ncohortcells"), str(ncell))
    for m in nsig_pos:
        put(macro_name(m, "cohortsigbetter"), str(nsig_pos[m]))
        put(macro_name(m, "cohortsigworse"), str(nsig_neg[m]))
    # range of forest LiRA AUC for the original model (random 2%) across datasets
    fo = S[(S.family == "forest") & (S.config == "medium") & (S.method == "original")].mia_lira_auc
    put(macro_name("forest", "origliramin"), fmt(fo.min(), None, 3))
    put(macro_name("forest", "origliramax"), fmt(fo.max(), None, 3))
    ft = S[(S.family == "mlp") & (S.method == "finetune")].speedup_gm
    put(macro_name("finetune", "speedmin"), fmt(ft.min(), None, 1))
    put(macro_name("finetune", "speedmax"), fmt(ft.max(), None, 1))
    rt = df[df.method == "retrain"].seconds
    # exact (eps, delta) check of the classic Gaussian calibration for every eps used (Balle & Wang 2018)
    from recallml import synth as SY
    dpc = meta["config"]["dp"]
    for eps in [dpc["eps_per_release"]] + dpc["ablation_eps"]:
        dl = SY.gaussian_exact_delta(SY.gaussian_sigma(1.0, eps, dpc["delta"]), 1.0, eps)
        man, ex = f"{dl:.1e}".split("e")
        put(macro_name("dpexactdelta", f"eps{eps:g}"), f"${man}{{\\times}}10^{{{int(ex)}}}$")
        # joint analysis of both releases as ONE Gaussian mechanism (Proposition 1 audit, 9 Dec 2026)
        dj = SY.cmr_joint_delta(2 * eps, eps, dpc["delta"])
        man, ex = f"{dj:.1e}".split("e")
        put(macro_name("dpjointdelta", f"eps{eps:g}"), f"${man}{{\\times}}10^{{{int(ex)}}}$")
        put(macro_name("dpjointeps", f"eps{eps:g}"), f"{SY.cmr_joint_epsilon(eps, dpc['delta']):.2f}")
        put(macro_name("dpjointmu", f"eps{eps:g}"), f"{SY.cmr_joint_mu(eps, dpc['delta']):.3f}")
    # encoder effect: retrain with an F-independent (retain-only) encoder vs the pool-encoder reference
    e = S[S.method == "retrain_indep_enc"]
    if len(e):
        put(macro_name("encidx", "ncells"), str(len(e)))
        put(macro_name("encidx", "utilsig"), str(int(((e.d_util - e.d_util_ci) > 0).sum() + ((e.d_util + e.d_util_ci) < 0).sum())))
        put(macro_name("encidx", "utilmaxabs"), fmt(e.d_util.abs().max(), None, 2))
        put(macro_name("encidx", "liramaxabs"), fmt(e.d_lira.abs().max(), None, 3))
        put(macro_name("encidx", "gutil"), f"{int(((-(e.d_util) + e.d_util_ci.fillna(np.inf)) <= UTIL_PP).sum())}")
    accounting_outputs(put, GEN_DIR)
    put(macro_name("retrain", "secmax"), fmt(rt.max(), None, 1))
    put(macro_name("retrain", "secmedian"), fmt(rt.median(), None, 1))
    lines = [f"\\newcommand{{{k}}}{{{v}}}" for k, v in sorted(mac.items())]
    return "\n".join(lines) + "\n", mac


def accounting_outputs(put, gen_dir):
    """Macros + table for repeated-request accounting and the hardened sampler (15 Dec 2026).
    Inputs: results/summary/accounting*.csv and results/raw/discrete_sampler.csv, written by
    experiments/privacy_accounting.py. Silently skipped if those files do not exist."""
    sm = os.path.join(ROOT, "results/summary")
    fa, fk = os.path.join(sm, "accounting.csv"), os.path.join(sm, "accounting_kmax.csv")
    if os.path.exists(fa):
        A = pd.read_csv(fa)
        for _, r in A.iterrows():
            tag = f"eps{r.eps_per_release:g}k{int(r.k)}"
            if int(r.k) in (1, 10, 100):
                put(macro_name("acc", "basic", tag), f"{r.basic_eps:.0f}" if r.basic_eps >= 10 else f"{r.basic_eps:.1f}")
                put(macro_name("acc", "adv", tag), f"{r.advanced_eps:.0f}")
                put(macro_name("acc", "cks", tag), f"{r.zcdp_cks_eps:.2f}")
                put(macro_name("acc", "bs", tag), f"{r.zcdp_bs_eps:.2f}")
                put(macro_name("acc", "gdp", tag), f"{r.gdp_exact_eps:.2f}")
            if int(r.k) == 1:
                put(macro_name("acc", "rhoreq", f"eps{r.eps_per_release:g}"), f"{r.rho:.4f}")
        e1 = A[A.eps_per_release == 1.0]
        lines = ["\\begin{tabular}{rrrrrr}", "\\toprule",
                 "$k$ & Basic & Advanced & zCDP (BS) & zCDP (CKS, ledger) & Exact GDP (ideal) \\\\", "\\midrule"]
        for _, r in e1.iterrows():
            lines.append(f"{int(r.k)} & {r.basic_eps:.1f} & {r.advanced_eps:.1f} & {r.zcdp_bs_eps:.2f} & "
                         f"{r.zcdp_cks_eps:.2f} & {r.gdp_exact_eps:.2f} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        write(os.path.join(gen_dir, "tab_accounting.tex"), "\n".join(lines) + "\n")
    if os.path.exists(fk):
        K = pd.read_csv(fk)
        for _, r in K.iterrows():
            put(macro_name("acc", "kmax", f"life{r.eps_life:g}", f"eps{r.eps_per_release:g}"), str(int(r.k_max)))
            put(macro_name("acc", "kmaxgrouptwo", f"life{r.eps_life:g}", f"eps{r.eps_per_release:g}"), str(int(r.k_max_group2)))
    fd = os.path.join(ROOT, "results/raw/discrete_sampler.csv")
    if os.path.exists(fd):
        Dd = pd.read_csv(fd)
        Dd["u"] = Dd.utility * 100.0                          # accuracy % / R^2 x 100 (pp)
        w = Dd.pivot_table(index=["dataset", "family", "config", "seed"], columns="sampler", values="u")
        diff = (w["discrete"] - w["ideal"]).reset_index(name="d")
        cells = [ci95(g.d) for _, g in diff.groupby(["dataset", "family", "config"])]
        put(macro_name("ds", "ncells"), str(len(cells)))
        put(macro_name("ds", "nseeds"), str(int(diff.seed.nunique())))
        put(macro_name("ds", "utilmaxabs"), fmt(max(abs(m) for m, h, n in cells), None, 2))
        put(macro_name("ds", "utilsig"), str(sum(1 for m, h, n in cells if np.isfinite(h) and (m - h > 0 or m + h < 0))))
        rs = Dd.groupby("sampler").release_seconds
        put(macro_name("ds", "relmsideal"), fmt(rs.median()["ideal"] * 1000, None, 1))
        put(macro_name("ds", "relmsdiscrete"), fmt(rs.median()["discrete"] * 1000, None, 1))
        put(macro_name("ds", "relmsmax"), fmt(rs.max()["discrete"] * 1000, None, 1))


# ----------------------------------------------------------------------------- figures
def figures(S, df, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "figure.dpi": 150})
    os.makedirs(figdir, exist_ok=True)
    marker = {"sisa": "s", "newton": "D", "exact_suffstat": "D", "warmstart": "v", "finetune": "o", "grad_ascent": "x",
              "grad_diff": "+", "scrub": "^", "rs_random_retrain": "1", "rs_copula_retrain": "2", "rs_cmr_retrain": "*",
              "rs_cmr_fast": "P", "original": "X", "retrain_alt_seed": "."}
    # Figure 1: Pareto, speed-up vs |dLiRA| and |dUtil|, medium random forget
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.4), sharex=False)
    for j, d in enumerate(["adult", "creditcard", "housing"]):
        for i, (col, lab) in enumerate([("d_util", "|$\\Delta$ utility| vs retrain (pp)"), ("d_lira", "|$\\Delta$ LiRA AUC| vs retrain")]):
            ax = axes[i, j]
            for fam, colr in zip(["linear", "forest", "mlp"], ["tab:blue", "tab:green", "tab:red"]):
                sub = S[(S.dataset == d) & (S.family == fam) & (S.config == "medium") & ~S.method.isin(["retrain", "original"])]
                for _, r in sub.iterrows():
                    if r.method not in marker or not np.isfinite(r.speedup_gm):
                        continue
                    ax.scatter(r.speedup_gm, abs(r[col]), marker=marker[r.method], color=colr, s=28 if r.method.startswith("rs_cmr") else 16)
            ax.set_xscale("log")
            ax.axvline(2.0, ls=":", c="gray", lw=0.8)
            ax.axhline(1.0 if col == "d_util" else 0.05, ls=":", c="gray", lw=0.8)
            if i == 0:
                ax.set_title(DS[d])
            if j == 0:
                ax.set_ylabel(lab)
            if i == 1:
                ax.set_xlabel("speed-up vs full retrain (log)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], ls="", marker=marker[m], color="k", label=NAMES[m].replace("\\textbf{CMR}", "CMR")) for m in
         ["sisa", "newton", "warmstart", "finetune", "grad_ascent", "grad_diff", "scrub", "rs_copula_retrain", "rs_cmr_retrain", "rs_cmr_fast", "retrain_alt_seed"]]
    h += [Line2D([], [], ls="-", color=c, label=FAM[f]) for f, c in zip(["linear", "forest", "mlp"], ["tab:blue", "tab:green", "tab:red"])]
    fig.legend(handles=h, loc="lower center", ncol=5, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(os.path.join(figdir, "pareto_medium.pdf"))
    fig.savefig(os.path.join(figdir, "pareto_medium.png"))
    plt.close(fig)

    # Figure 2: LiRA AUC vs forget size, forest and mlp
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.8), sharey="row")
    sizes = ["small", "medium", "large"]
    for i, fam in enumerate(["forest", "mlp"]):
        for j, d in enumerate(["adult", "creditcard", "housing"]):
            ax = axes[i, j]
            for m in ["original", "retrain", "sisa", "finetune", "scrub", "rs_cmr_retrain", "rs_cmr_fast"]:
                sub = S[(S.dataset == d) & (S.family == fam) & (S.method == m)].set_index("config")
                if not all(c in sub.index for c in sizes):
                    continue
                ax.errorbar(range(3), [sub.loc[c, "mia_lira_auc"] for c in sizes],
                            yerr=[sub.loc[c, "mia_lira_auc_ci"] for c in sizes], marker=marker.get(m, "o"), ms=4,
                            lw=1, capsize=2, label=NAMES[m].replace("\\textbf{CMR}", "CMR"))
            ax.axhline(0.5, ls=":", c="gray", lw=0.8)
            ax.set_xticks(range(3), ["0.5%", "2%", "10%"])
            if i == 0:
                ax.set_title(DS[d])
            if j == 0:
                ax.set_ylabel(f"{FAM[fam]}\nLiRA AUC on $F$")
    hs, ls = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in ls:
                hs.append(hh); ls.append(ll)
    fig.legend(hs, ls, loc="lower center", ncol=4, fontsize=6.5, frameon=False)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(figdir, "lira_vs_size.pdf"))
    fig.savefig(os.path.join(figdir, "lira_vs_size.png"))
    plt.close(fig)

    # Figure 3: cohort deletion, subgroup utility
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7))
    meths = ["original", "retrain", "sisa", "rs_copula_retrain", "rs_cmr_retrain", "rs_cmr_fast"]
    for j, d in enumerate(["adult", "creditcard", "housing"]):
        ax = axes[j]
        col = "sub_rmse" if d == "housing" else "sub_acc"
        for k, fam in enumerate(["linear", "forest", "mlp"]):
            for q, m in enumerate(meths):
                r = S[(S.dataset == d) & (S.family == fam) & (S.config == "cluster") & (S.method == m)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.bar(k + (q - 2.5) * 0.13, r[col], 0.12, yerr=r[col + "_ci"], capsize=1.5,
                       color=plt.cm.tab10(q), label=NAMES[m].replace("\\textbf{CMR}", "CMR") if k == 0 else None)
        ax.set_xticks(range(3), ["Linear", "RF", "MLP"])
        ax.set_title(DS[d] + ("\n(cohort RMSE, lower is better)" if d == "housing" else "\n(cohort accuracy)"))
        lo = S[(S.dataset == d) & (S.config == "cluster")][col].min()
        ax.set_ylim(max(0, lo * 0.85), 1.05 if d != "housing" else None)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=6, fontsize=6, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(figdir, "cohort.pdf"))
    fig.savefig(os.path.join(figdir, "cohort.png"))
    plt.close(fig)


ASSURANCE = {
    "retrain": "data-level (exact, given provenance)", "sisa": "data-level (exact w.r.t. the SISA ensemble)",
    "exact_suffstat": "data-level (exact up to floating point)", "warmstart": "data-level (convex optimum, up to optimiser tolerance)",
    "newton": "behavioural (one Newton step; no certificate without loss perturbation)",
    "finetune": "behavioural", "grad_ascent": "behavioural", "grad_diff": "behavioural", "scrub": "behavioural",
    "rs_random_retrain": "data-level for individuals (replacement independent of F)",
    "rs_copula_retrain": "data-level for individuals (replacement independent of F)",
    "rs_cmr_retrain": "formal: (2eps, 2delta)-DP per forgotten record, eps=1 per release, delta=1e-5 (Prop. 1); aggregates of F retained by design",
    "rs_cmr_fast": "behavioural (starts from the original model)",
    "retrain_indep_enc": "data-level (exact retrain with preprocessing refit on R)",
}


def example_report(df, P, meta, out_json, out_tex, d="creditcard", f="forest", c="cluster", m="rs_cmr_retrain", seed=0):
    x = df[(df.dataset == d) & (df.family == f) & (df.config == c) & (df.seed == seed)]
    r = x[x.method == m].iloc[0]
    ref = x[x.method == "retrain"].iloc[0]
    floor = x[x.method == "retrain_alt_seed"].iloc[0]
    pr = P[(P.dataset == d) & (P.config == c) & (P.seed == seed) & (P.generator == "cmr")]
    rep = {
        "job": {"dataset": d, "dataset_sha256_file": "configs/data.sha256", "model_family": f, "forget_set": c,
                "n_forget": int(r.n_forget), "seed": int(seed), "method": m, "software": {k: meta[k] for k in ["python", "numpy", "torch", "sklearn"]}},
        "assurance_level": ASSURANCE.get(m, "behavioural"),
        "forgetting_effectiveness": {"forget_acc": round(r.forget_acc, 4), "forget_acc_reference": round(ref.forget_acc, 4),
                                     "lira_auc": round(r.mia_lira_auc, 4), "lira_auc_reference": round(ref.mia_lira_auc, 4),
                                     "lira_auc_noise_floor": round(floor.mia_lira_auc, 4),
                                     "loss_mia_auc": round(r.mia_loss_auc, 4), "loss_mia_auc_reference": round(ref.mia_loss_auc, 4)},
        "retained_utility": {"test_acc": round(r.test_acc, 4), "test_acc_reference": round(ref.test_acc, 4),
                             "test_f1": round(r.test_f1, 4), "test_ece": round(r.test_ece, 4), "cohort_acc": round(r.sub_acc, 4),
                             "cohort_acc_reference": round(ref.sub_acc, 4)},
        "reference_comparison": {"test_agreement": round(r.test_agree_ref, 4), "noise_floor_test_agreement": round(floor.test_agree_ref, 4),
                                 "forget_mean_abs_score_diff": round(r.forget_absdiff_ref, 4)},
        "replacement_privacy": ({k: (round(v, 4) if isinstance(v, float) else int(v)) for k, v in pr.iloc[0].items()
                                 if k.startswith(("synth_", "heldout_"))} if len(pr) else None),
        "compute": {"seconds": round(r.seconds, 3), "retrain_seconds": round(r.retrain_seconds, 3), "speedup": round(r.speedup, 3)},
        "known_limitations": ["evidence is behavioural for the listed attacks only (loss-threshold, offline LiRA with 8 shadows)",
                              "encoder statistics were fit on the pool including F",
                              "aggregate (population-level) information about F is retained by design",
                              "single seed shown; see paper for 5-seed CIs"],
    }
    json.dump(rep, open(out_json, "w"), indent=1, default=float)
    write(out_tex, "\\begin{verbatim}\n" + json.dumps(rep, indent=1, default=float)[:3800] + "\n\\end{verbatim}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.join(ROOT, "results/raw"))
    ap.add_argument("--summary", default=os.path.join(ROOT, "results/summary"))
    ap.add_argument("--gen", default=os.path.join(ROOT, "paper/generated"))
    ap.add_argument("--fig", default=os.path.join(ROOT, "figures"))
    a = ap.parse_args()
    os.makedirs(a.summary, exist_ok=True)
    os.makedirs(a.gen, exist_ok=True)
    df = pd.read_csv(os.path.join(a.raw, "main.csv"))
    P = pd.read_csv(os.path.join(a.raw, "synth_privacy.csv"))
    meta = json.load(open(os.path.join(a.raw, "meta.json")))
    df = add_paired(df)
    S = summarize(df)
    G = gate_cells(S)
    S.to_csv(os.path.join(a.summary, "summary.csv"), index=False)
    G.to_csv(os.path.join(a.summary, "gate_cells.csv"), index=False)
    for d in ["adult", "creditcard", "housing"]:
        table_main(S, d, os.path.join(a.gen, f"tab_main_{d}.tex"))
    table_gates(G, os.path.join(a.gen, "tab_gates.tex"))
    table_cohort(S, os.path.join(a.gen, "tab_cohort.tex"))
    table_ablation(S, os.path.join(a.gen, "tab_ablation.tex"))
    table_privacy(P, os.path.join(a.gen, "tab_privacy.tex"))
    table_datasets(meta, df, os.path.join(a.gen, "tab_datasets.tex"))
    global GEN_DIR
    GEN_DIR = a.gen
    text, mac = macros(S, G, df, meta, P)
    write(os.path.join(a.gen, "numbers.tex"), text)
    json.dump(mac, open(os.path.join(a.summary, "numbers.json"), "w"), indent=0)
    figures(S, df, a.fig)
    example_report(df, P, meta, os.path.join(a.summary, "example_report.json"), os.path.join(a.gen, "example_report.tex"))
    print(f"rows={len(df)} cells={len(S)} macros={len(mac)}")


if __name__ == "__main__":
    main()

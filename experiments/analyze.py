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
    hardened_threshold_outputs(put)
    discrete_benchmark_outputs(put, GEN_DIR, RAW_FLOAT, G)
    attack_outputs(put, GEN_DIR, RAW_FLOAT)
    from experiments.cohort_analysis import cohort_study_outputs
    cohort_study_outputs(put, GEN_DIR, SUMMARY_DIR, macro_name, write)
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


def hardened_threshold_outputs(put):
    """16 Dec 2026 audit: the hardened path is proven rho = 3/(4c^2)-zCDP (CKS Thm 14). Via CKS Cor 13
    this implies Proposition 1's (2 eps, 2 delta) only for eps below a threshold eps*; emit eps* at
    delta = 1e-5 (the paper's delta) and 1e-3 (to show the dependence)."""
    import sys
    sys.path.insert(0, ROOT)
    from recallml import accounting as AC
    from scipy.optimize import brentq
    for d, tag in [(1e-5, "five"), (1e-3, "three")]:
        f = lambda e: AC.zcdp_epsilon_cks(AC.cmr_request_rho(e, d), 2 * d) - 2 * e
        put(macro_name("hd", "epsstar", tag), fmt(brentq(f, 4.0, 80.0, xtol=1e-6), None, 1))


DBM_AFFECTED = ["rs_cmr_retrain", "rs_cmr_fast", "rs_cmr_eps0.25_fast", "rs_cmr_eps4_fast",
                "rs_cmr_nodp_fast", "rs_gradmatch_fast"]
DBM_TIMING = {"seconds", "retrain_seconds", "speedup", "train_seconds", "sisa_single_shard_seconds"}


def discrete_benchmark_outputs(put, gen_dir, df_float, G_float, raw_discrete=None):
    """Benchmark rerun on the hardened path (sampler="discrete"), 15 Dec 2026.
    Input: results/raw_discrete/main.csv from `run_experiments.py --sampler discrete` (same config,
    same public seeds; discrete noise from public random.Random seeds, so an evaluation, not a
    private release). Emits macros \\RDbm* and paper/generated/tab_discrete_bench.tex. Skipped if absent.

    Rows of methods that never touch the CMR releases must match the float run exactly (non-timing
    columns); that is checked and reported. The six CMR-dependent methods are compared paired by
    seed (discrete minus float) and through the same gates as the main tables."""
    raw_discrete = raw_discrete or os.path.join(ROOT, "results/raw_discrete")
    fm = os.path.join(raw_discrete, "main.csv")
    if not os.path.exists(fm):
        return
    dd = pd.read_csv(fm)
    for col in df_float.columns:                      # partial runs (e.g. one dataset) lack some columns
        if col not in dd:
            dd[col] = np.nan
    key = ["dataset", "family", "config", "seed", "method"]
    put(macro_name("dbm", "nruns"), f"{len(dd):,}".replace(",", "{,}"))
    # 1. untouched methods: identical to the float run?
    fl = df_float.set_index(key)
    un = dd[~dd.method.isin(DBM_AFFECTED)].set_index(key)
    cols = [c for c in un.columns if c in fl.columns and c not in DBM_TIMING and pd.api.types.is_numeric_dtype(un[c])]
    a, b = un[cols], fl.loc[un.index, cols]
    same = ((a - b).abs().fillna(0) <= 1e-9) | (a.isna() & b.isna())
    put(macro_name("dbm", "untouchedrows"), f"{len(un):,}".replace(",", "{,}"))
    put(macro_name("dbm", "untouchedidentical"), f"{int(same.all(axis=1).sum()):,}".replace(",", "{,}"))
    # run-to-run drift of untouched rows per family (MLP training is not bit-reproducible under
    # different CPU load, REPRODUCIBILITY.md): the floor against which discrete-float gaps are read
    ua = add_paired(dd[~dd.method.isin(DBM_AFFECTED)]).set_index(key)
    ub = add_paired(df_float).set_index(key).loc[ua.index]
    for fam in ["linear", "forest", "mlp"]:
        msk = ua.index.get_level_values("family") == fam
        same_f = same.all(axis=1)[msk]
        put(macro_name("dbm", "untouched", fam, "rows"), str(int(msk.sum())))
        put(macro_name("dbm", "untouched", fam, "identical"), str(int(same_f.sum())))
        put(macro_name("dbm", "untouched", fam, "utilmaxabs"), fmt((ua.util[msk] - ub.util[msk]).abs().max(), None, 2))
        put(macro_name("dbm", "untouched", fam, "liramaxabs"),
            fmt((ua.mia_lira_auc[msk] - ub.mia_lira_auc[msk]).abs().max(), None, 3))
        dif = (a - b).abs()[msk]
        mx = float(np.nanmax(dif.values)) if dif.size else 0.0
        mant, ex = f"{mx:.0e}".split("e") if mx > 0 else ("0", "0")
        put(macro_name("dbm", "untouched", fam, "maxanydiff"), f"${mant}{{\\times}}10^{{{int(ex)}}}$" if mx > 0 else "$0$")
        badidx = same_f.index[~same_f.values]
        put(macro_name("dbm", "untouched", fam, "badcells"),
            str(len({(i[0], i[3]) for i in badidx})))                 # distinct (dataset, seed)
        put(macro_name("dbm", "untouched", fam, "badcols"),
            str(int((~((dif <= 1e-9) | (a[msk].isna() & b[msk].isna()))).any().sum())))
    # 2. paired discrete - float for the affected methods
    dd2 = add_paired(dd)
    S2 = summarize(dd2)
    G2 = gate_cells(S2)
    both = dd2[dd2.method.isin(DBM_AFFECTED)].set_index(key)
    fa = add_paired(df_float).set_index(key)
    j = both[["d_util", "mia_lira_auc", "util"]].join(fa[["d_util", "mia_lira_auc", "util"]], rsuffix="_f", how="inner")
    j["du"] = j.util - j.util_f
    j["dl"] = j.mia_lira_auc - j.mia_lira_auc_f
    j = j.reset_index()
    rows = []
    for m in DBM_AFFECTED:
        for fam in ["linear", "forest", "mlp"]:
            x = j[(j.method == m) & (j.family == fam)]
            if x.empty:
                continue
            cu = [ci95(g.du) for _, g in x.groupby(["dataset", "config"])]
            cl = [ci95(g.dl) for _, g in x.groupby(["dataset", "config"])]
            gd = G2[(G2.method == m) & (G2.family == fam)]
            gf = G_float[(G_float.method == m) & (G_float.family == fam)]
            gf = gf[gf.set_index(["dataset", "config"]).index.isin(gd.set_index(["dataset", "config"]).index)]
            r = dict(method=m, family=fam, ncells=len(cu),
                     util_maxabs=max(abs(v[0]) for v in cu), util_sig=sum(1 for v, h, n in cu if np.isfinite(h) and (v - h > 0 or v + h < 0)),
                     lira_maxabs=max(abs(v[0]) for v in cl), lira_sig=sum(1 for v, h, n in cl if np.isfinite(h) and (v - h > 0 or v + h < 0)),
                     gutil_f=int(gf.g_util.sum()), gutil_d=int(gd.g_util.sum()),
                     gforget_f=int(gf.g_forget.sum()), gforget_d=int(gd.g_forget.sum()),
                     gall_f=int(gf.g_all.sum()), gall_d=int(gd.g_all.sum()), ng=len(gd))
            rows.append(r)
            for g in ["gutil", "gforget", "gall"]:
                put(macro_name("dbm", fam, m, g), f"{r[g + '_d']}/{r['ng']}")
                put(macro_name("dbm", fam, m, g, "float"), f"{r[g + '_f']}/{r['ng']}")
            put(macro_name("dbm", fam, m, "utilmaxabs"), fmt(r["util_maxabs"], None, 2))
            put(macro_name("dbm", fam, m, "utilsig"), str(r["util_sig"]))
            put(macro_name("dbm", fam, m, "liramaxabs"), fmt(r["lira_maxabs"], None, 3))
            put(macro_name("dbm", fam, m, "lirasig"), str(r["lira_sig"]))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(SUMMARY_DIR, "discrete_benchmark.csv"), index=False)
    # direction and per-seed spread of discrete - float; the no-DP rows change only the random stream
    for m in ["rs_cmr_retrain", "rs_cmr_fast", "rs_cmr_nodp_fast"]:
        x = j[j.method == m]
        put(macro_name("dbm", m, "meandu"), fmt(x.du.mean(), None, 2, sign=True))
        put(macro_name("dbm", m, "meandl"), fmt(x.dl.mean(), None, 4, sign=True))
        put(macro_name("dbm", m, "sddu"), fmt(x.du.std(), None, 2))
        put(macro_name("dbm", m, "sddl"), fmt(x.dl.std(), None, 3))
    flips = [(r.gutil_d - r.gutil_f, r.gforget_d - r.gforget_f) for _, r in R.iterrows()]
    put(macro_name("dbm", "gateflipsup"), str(sum(max(a, 0) + max(b, 0) for a, b in flips)))
    put(macro_name("dbm", "gateflipsdown"), str(sum(max(-a, 0) + max(-b, 0) for a, b in flips)))
    for m in ["rs_cmr_retrain", "rs_cmr_fast"]:
        x = R[R.method == m]
        put(macro_name("dbm", m, "ncells"), str(int(x.ncells.sum())))
        put(macro_name("dbm", m, "utilsig"), str(int(x.util_sig.sum())))
        put(macro_name("dbm", m, "lirasig"), str(int(x.lira_sig.sum())))
        put(macro_name("dbm", m, "utilmaxabs"), fmt(x.util_maxabs.max(), None, 2))
        put(macro_name("dbm", m, "liramaxabs"), fmt(x.lira_maxabs.max(), None, 3))
    allx = R
    put(macro_name("dbm", "all", "ncells"), str(int(allx.ncells.sum())))
    put(macro_name("dbm", "all", "utilsig"), str(int(allx.util_sig.sum())))
    put(macro_name("dbm", "all", "lirasig"), str(int(allx.lira_sig.sum())))
    # cohort: CMR+retrain vs retrain, significant better/worse cells on the discrete run
    cl = dd[dd.config == "cluster"].copy()
    cl["subu"] = np.where(cl.task == "binary", 100 * cl.sub_acc, -cl.sub_rmse)
    piv = cl.pivot_table(index=["dataset", "family", "seed"], columns="method", values="subu")
    nb = nw = nc = 0
    for _, x in piv.groupby(level=[0, 1]):
        mu, h, _ = ci95(x["rs_cmr_retrain"] - x["retrain"])
        nc += 1
        nb += int(mu - h > 0)
        nw += int(mu + h < 0)
    put(macro_name("dbm", "cohortsigbetter"), str(nb))
    put(macro_name("dbm", "cohortsigworse"), str(nw))
    put(macro_name("dbm", "ncohortcells"), str(nc))
    # release time: CMR generation seconds are not separated in the CSV; report CMR+retrain wall time ratio
    t = dd[dd.method == "rs_cmr_retrain"].set_index(key).seconds.to_frame("d").join(
        df_float[df_float.method == "rs_cmr_retrain"].set_index(key).seconds.to_frame("f"), how="inner")
    put(macro_name("dbm", "cmrsecmediand"), fmt(t.d.median(), None, 2))
    put(macro_name("dbm", "cmrsecmedianf"), fmt(t.f.median(), None, 2))
    lab = {"rs_cmr_retrain": "CMR + retrain", "rs_cmr_fast": "CMR fast", "rs_cmr_eps0.25_fast": "CMR fast, $\\varepsilon{=}0.25$",
           "rs_cmr_eps4_fast": "CMR fast, $\\varepsilon{=}4$", "rs_cmr_nodp_fast": "CMR fast, no DP$^\\dagger$",
           "rs_gradmatch_fast": "Grad.-matched fast$^\\dagger$"}
    lines = ["\\begin{tabular}{llrcccrr}", "\\toprule",
             "Method & Family & Cells & Util.\\ gate & LiRA gate & All gates & $\\max|\\Delta u|$ (pp) & $\\max|\\Delta\\mathrm{AUC}|$ \\\\",
             " & & & float$\\to$disc. & float$\\to$disc. & float$\\to$disc. & (\\#CI$\\not\\ni0$) & (\\#CI$\\not\\ni0$) \\\\", "\\midrule"]
    for _, r in R.iterrows():
        lines.append(f"{lab[r.method]} & {r.family} & {r.ncells} & {r.gutil_f}$\\to${r.gutil_d} & {r.gforget_f}$\\to${r.gforget_d} & "
                     f"{r.gall_f}$\\to${r.gall_d} & {r.util_maxabs:.2f} ({r.util_sig}) & {r.lira_maxabs:.3f} ({r.lira_sig}) \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(gen_dir, "tab_discrete_bench.tex"), "\n".join(lines) + "\n")


# ----------------------------------------------------------------------------- stronger attacks (v0.2.4)
ATK_METHODS = ["original", "retrain_alt_seed", "sisa", "newton", "exact_suffstat", "warmstart", "finetune",
               "grad_ascent", "grad_diff", "scrub", "rs_cmr_retrain", "rs_cmr_fast"]
ATK_KEYS = {"lira8": "mia_lira_auc", "off64": "off64_auc", "on64": "on64_auc"}


def load_attacks(raw_attacks=None):
    import glob
    raw_attacks = raw_attacks or os.path.join(ROOT, "results/raw_attacks")
    f = os.path.join(raw_attacks, "attacks.csv")
    files = [f] if os.path.exists(f) else sorted(glob.glob(os.path.join(raw_attacks, "part_*", "attacks.csv")))
    return pd.concat([pd.read_csv(x) for x in files], ignore_index=True) if files else None


def attack_outputs(put, gen_dir, df_float, raw_attacks=None):
    """Online LiRA (K shadows) and the difference attack, 17 Dec 2026.
    Input: results/raw_attacks/attacks.csv from experiments/strong_attacks.py. Emits macros \\RAtk*,
    results/summary/attacks_summary.csv, attacks_gates.csv and paper/generated/tab_attacks*.tex. Skipped if absent."""
    A_ = load_attacks(raw_attacks)
    if A_ is None:
        return
    key = ["dataset", "family", "config", "seed", "method"]
    put(macro_name("atk", "nruns"), f"{len(A_):,}".replace(",", "{,}"))
    put(macro_name("atk", "shadows"), str(int(A_.shadows.max())))
    put(macro_name("atk", "shadowsmin"), str(int(A_.shadows.min())))
    put(macro_name("atk", "inshadows"), str(int(A_.shadows.max()) // 2))
    # 1. reproduction check: the 8-shadow offline LiRA re-derived here vs the benchmark's main.csv
    fl = df_float.set_index(key)
    j = A_.set_index(key).join(fl[["mia_lira_auc"]], rsuffix="_main", how="inner")
    dd = (j.mia_lira_auc - j.mia_lira_auc_main).abs()
    put(macro_name("atk", "reprorows"), f"{len(j):,}".replace(",", "{,}"))
    put(macro_name("atk", "reproidentical"), f"{int((dd <= 1e-9).sum()):,}".replace(",", "{,}"))
    put(macro_name("atk", "repromaxabs"), fmt(dd.max(), None, 3))
    for fam in ["linear", "forest", "mlp"]:
        m = j.index.get_level_values("family") == fam
        put(macro_name("atk", "repro", fam, "identical"), str(int((dd[m] <= 1e-9).sum())))
        put(macro_name("atk", "repro", fam, "rows"), str(int(m.sum())))
    # 2. paired differences vs retrain, per seed
    ref = A_[A_.method == "retrain"].set_index(key[:-1])
    cols = ["mia_lira_auc", "off64_auc", "on64_auc", "on64_tpr01", "on64_tpr001", "off64_tpr01",
            "diff_raw_auc", "diff_raw_tpr01", "diff_cal_auc", "diff_cal_tpr01"]
    B = A_.join(ref[cols], on=key[:-1], rsuffix="_ref")
    for c in ["mia_lira_auc", "off64_auc", "on64_auc", "diff_cal_auc", "diff_raw_auc"]:
        B["d_" + c] = B[c] - B[c + "_ref"]
    rows = []
    for (d, f, c, m), g in B.groupby(["dataset", "family", "config", "method"]):
        r = dict(dataset=d, family=f, config=c, method=m, n=len(g))
        for col in cols + [x for x in B.columns if x.startswith("d_")]:
            r[col], r[col + "_ci"], _ = ci95(g[col])
        rows.append(r)
    SA = pd.DataFrame(rows)
    SA.to_csv(os.path.join(SUMMARY_DIR, "attacks_summary.csv"), index=False)
    # 3. forgetting gate (same rule as the main tables: |dAUC| + CI <= LIRA_TOL) under each attack
    gl = []
    for (m, f), g in SA[SA.method.isin(ATK_METHODS)].groupby(["method", "family"]):
        r = dict(method=m, family=f, cells=len(g))
        for a, col in ATK_KEYS.items():
            dcol = "d_" + col
            r["g_" + a] = int(((g[dcol].abs() + g[dcol + "_ci"].fillna(np.inf)) <= LIRA_TOL).sum())
        gl.append(r)
    GA = pd.DataFrame(gl)
    GA["order"] = GA.method.map({m: i for i, m in enumerate(ATK_METHODS)})
    GA["forder"] = GA.family.map({"linear": 0, "forest": 1, "mlp": 2})
    GA = GA.sort_values(["forder", "order"]).drop(columns=["order", "forder"])
    GA.to_csv(os.path.join(SUMMARY_DIR, "attacks_gates.csv"), index=False)
    for a in ATK_KEYS:
        put(macro_name("atk", "gate", a, "total"), str(int(GA["g_" + a].sum())))
    put(macro_name("atk", "gate", "cells"), str(int(GA.cells.sum())))
    for _, r in GA.iterrows():
        for a in ATK_KEYS:
            put(macro_name("atk", "g", r.family, r.method, a), str(int(r["g_" + a])))
        put(macro_name("atk", "g", r.family, r.method, "cells"), str(int(r.cells)))
    for fam in ["linear", "forest", "mlp"]:
        for a in ATK_KEYS:
            put(macro_name("atk", "gate", fam, a), str(int(GA[GA.family == fam]["g_" + a].sum())))
        put(macro_name("atk", "gate", fam, "cells"), str(int(GA[GA.family == fam].cells.sum())))
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Family & Method & Cells & 8 shadows, offline & %s OUT, offline & %s, online \\\\" % (
                 int(A_.shadows.max()) // 2, int(A_.shadows.max())), "\\midrule"]
    for _, r in GA.iterrows():
        lines.append(f"{FAM[r.family]} & {NAMES[r.method]} & {r.cells} & {r.g_lira8} & {r.g_off64} & {r.g_on64} \\\\")
    lines.append("\\midrule")
    lines.append(f"\\multicolumn{{2}}{{l}}{{All}} & {GA.cells.sum()} & {GA.g_lira8.sum()} & {GA.g_off64.sum()} & {GA.g_on64.sum()} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    write(os.path.join(gen_dir, "tab_attacks_gates.tex"), "\n".join(lines) + "\n")
    # 4. attack strength on the ORIGINAL model and on retrain (2% random forget set)
    for fam in ["linear", "forest", "mlp"]:
        for m in ["original", "retrain"]:
            x = SA[(SA.family == fam) & (SA.config == "medium") & (SA.method == m)]
            if x.empty:
                continue
            for a, col in ATK_KEYS.items():
                put(macro_name("atk", fam, m, a, "min"), fmt(x[col].min(), None, 3))
                put(macro_name("atk", fam, m, a, "max"), fmt(x[col].max(), None, 3))
            for t in ["on64_tpr01", "off64_tpr01"]:
                put(macro_name("atk", fam, m, t, "max"), fmt(100 * x[t].max(), None, 1))
                put(macro_name("atk", fam, m, t, "min"), fmt(100 * x[t].min(), None, 1))
    # 5. difference attack (before vs after unlearning)
    D_ = SA[SA.method != "original"]
    for fam in ["linear", "forest", "mlp"]:
        for m in ["retrain", "retrain_alt_seed", "sisa", "rs_cmr_retrain", "finetune", "scrub", "newton", "exact_suffstat"]:
            x = D_[(D_.family == fam) & (D_.method == m)]
            if x.empty:
                continue
            for col in ["diff_cal_auc", "diff_raw_auc"]:
                put(macro_name("atk", fam, m, col.replace("_auc", ""), "min"), fmt(x[col].min(), None, 3))
                put(macro_name("atk", fam, m, col.replace("_auc", ""), "max"), fmt(x[col].max(), None, 3))
            put(macro_name("atk", fam, m, "diffcaltpr", "max"), fmt(100 * x.diff_cal_tpr01.max(), None, 1))
            # cells where the calibrated difference attack beats chance (CI excludes 0.5)
            put(macro_name("atk", fam, m, "diffcalsig"), str(int(((x.diff_cal_auc - x.diff_cal_auc_ci) > 0.5).sum())))
            put(macro_name("atk", fam, m, "cells"), str(len(x)))
    # difference vs plain online LiRA on the same (retrained) model: how much the 'before' model adds
    rt = SA[SA.method == "retrain"]
    put(macro_name("atk", "retrain", "diffcalsig"), str(int(((rt.diff_cal_auc - rt.diff_cal_auc_ci) > 0.5).sum())))
    put(macro_name("atk", "retrain", "cells"), str(len(rt)))
    put(macro_name("atk", "retrain", "onsig"), str(int(((rt.on64_auc - rt.on64_auc_ci) > 0.5).sum())))
    # table: 2% random + cohort, per method, calibrated difference-attack AUC per dataset
    tl = ["\\begin{tabular}{llcccccc}", "\\toprule",
          " & & \\multicolumn{3}{c}{2\\% random forget set} & \\multicolumn{3}{c}{2\\% cohort} \\\\",
          "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
          "Family & Method & " + " & ".join(DS[d] for d in ["adult", "creditcard", "housing"]) * 1 + " & "
          + " & ".join(DS[d] for d in ["adult", "creditcard", "housing"]) + " \\\\", "\\midrule"]
    for fam in ["linear", "forest", "mlp"]:
        for m in ["retrain", "retrain_alt_seed", "sisa", "newton", "exact_suffstat", "warmstart", "finetune",
                  "grad_ascent", "grad_diff", "scrub", "rs_cmr_retrain", "rs_cmr_fast"]:
            cells = []
            for c in ["medium", "cluster"]:
                for d in ["adult", "creditcard", "housing"]:
                    x = D_[(D_.family == fam) & (D_.method == m) & (D_.config == c) & (D_.dataset == d)]
                    cells.append("--" if x.empty else fmt(x.diff_cal_auc.iloc[0], x.diff_cal_auc_ci.iloc[0], 3))
            if all(v == "--" for v in cells):
                continue
            tl.append(f"{FAM[fam]} & {NAMES[m]} & " + " & ".join(cells) + " \\\\")
        tl.append("\\midrule")
    tl[-1] = "\\bottomrule"
    tl.append("\\end{tabular}")
    write(os.path.join(gen_dir, "tab_attacks_diff.tex"), "\n".join(tl) + "\n")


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
    from experiments.cohort_analysis import cohort_study_figures
    cohort_study_figures(SUMMARY_DIR, figdir)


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
    global RAW_FLOAT
    RAW_FLOAT = df.copy()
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
    global GEN_DIR, SUMMARY_DIR
    GEN_DIR, SUMMARY_DIR = a.gen, a.summary
    text, mac = macros(S, G, df, meta, P)
    write(os.path.join(a.gen, "numbers.tex"), text)
    json.dump(mac, open(os.path.join(a.summary, "numbers.json"), "w"), indent=0)
    figures(S, df, a.fig)
    example_report(df, P, meta, os.path.join(a.summary, "example_report.json"), os.path.join(a.gen, "example_report.tex"))
    print(f"rows={len(df)} cells={len(S)} macros={len(mac)}")


if __name__ == "__main__":
    main()

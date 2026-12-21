r"""Summary CSVs, LaTeX tables, \RCoh* macros, and figures for the v0.2.5 controlled cohort study."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from recallml import cohort_stats as CS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAM = {"linear": "Linear (LR/Ridge)", "forest": "Random forest", "mlp": "MLP"}
DS = {"adult": "Adult", "creditcard": "Credit-Card Fraud", "housing": "California Housing"}
PAT_SHORT = {
    "random": "Random",
    "label_skewed": "Label",
    "feature_skewed": "Feature",
    "geo_clustered": "Geo",
}


def cohort_study_outputs(put, gen_dir, summary_dir, macro_name, write_fn):
    raw_csv = os.path.join(ROOT, "results/raw_cohort/cohort.csv")
    if not os.path.exists(raw_csv):
        return
    C = pd.read_csv(raw_csv)
    C["util"] = np.where(C.task == "binary", C.test_acc * 100.0, C.test_r2 * 100.0)
    n_seeds = int(C.seed.nunique())
    n_runs = int(len(C))
    put(macro_name("coh", "nseeds"), str(n_seeds))
    put(macro_name("coh", "nruns"), f"{n_runs:,}".replace(",", "{,}"))

    def pair_table(mA, mB, comp_name):
        a = C[C.method == mA].set_index(["dataset", "pattern", "family", "seed"])["util"]
        b = C[C.method == mB].set_index(["dataset", "pattern", "family", "seed"])["util"]
        diff = (a - b).dropna()
        rows = []
        for (d, p, f), x in diff.groupby(level=[0, 1, 2]):
            s = CS.paired_summary(x.values)
            sub_col = "sub_rmse" if d == "housing" else "sub_acc"
            sub_scale = 1.0 if d == "housing" else 100.0
            sa = C[(C.method == mA) & (C.dataset == d) & (C.pattern == p) & (C.family == f)].set_index("seed")[sub_col] * sub_scale
            sb = C[(C.method == mB) & (C.dataset == d) & (C.pattern == p) & (C.family == f)].set_index("seed")[sub_col] * sub_scale
            sdiff = (sa - sb).dropna()
            ss = CS.paired_summary(sdiff.values) if len(sdiff) >= 2 else dict(
                mean=np.nan, ci95_half=np.nan, cohens_d=np.nan, p_ttest=np.nan
            )
            rows.append(dict(comparison=comp_name, dataset=d, pattern=p, family=f) | s | dict(
                sub_metric=sub_col, sub_mean=ss["mean"], sub_ci95_half=ss["ci95_half"],
                sub_cohens_d=ss["cohens_d"], sub_p_ttest=ss["p_ttest"],
            ))
        out = pd.DataFrame(rows)
        out["p_holm"] = CS.holm_bonferroni(out["p_ttest"].values)
        st = out["pattern"] != "random"
        out["p_holm_struct"] = np.nan
        out.loc[st, "p_holm_struct"] = CS.holm_bonferroni(out.loc[st, "p_ttest"].values)
        return out

    P_cc = pair_table("cmr", "copula", "cmr_vs_copula")
    P_cr = pair_table("cmr", "retrain", "cmr_vs_retrain")
    P_kr = pair_table("copula", "retrain", "copula_vs_retrain")
    ALL = pd.concat([P_cc, P_cr, P_kr], ignore_index=True)
    ALL.to_csv(os.path.join(summary_dir, "cohort_study.csv"), index=False)

    put(macro_name("coh", "ncells"), str(len(P_cc)))
    put(macro_name("coh", "nstruct"), str(int((P_cc.pattern != "random").sum())))
    for tag, T in [("cc", P_cc), ("cr", P_cr), ("kr", P_kr)]:
        put(macro_name("coh", tag, "sigpos"), str(int(((T["mean"] > 0) & (T["p_holm"] < 0.05)).sum())))
        put(macro_name("coh", tag, "signeg"), str(int(((T["mean"] < 0) & (T["p_holm"] < 0.05)).sum())))
        st = T[T.pattern != "random"]
        put(macro_name("coh", tag, "structsigpos"), str(int(((st["mean"] > 0) & (st["p_holm_struct"] < 0.05)).sum())))
        put(macro_name("coh", tag, "structsigneg"), str(int(((st["mean"] < 0) & (st["p_holm_struct"] < 0.05)).sum())))
        put(macro_name("coh", tag, "meandelta"), f"{T['mean'].mean():+.2f}")
        put(macro_name("coh", tag, "medmde"), f"{T['mde80'].median():.2f}")
        put(macro_name("coh", tag, "min"), f"{T['mean'].min():+.2f}")
        put(macro_name("coh", tag, "max"), f"{T['mean'].max():+.2f}")

    for tag, T in [("cc", P_cc), ("cr", P_cr), ("kr", P_kr)]:
        for _, r in T.iterrows():
            kbase = (tag, r.dataset, r.pattern.replace("_", ""), r.family)
            put(macro_name("coh", *kbase, "d"), f"{r['mean']:+.2f}")
            put(macro_name("coh", *kbase, "ci"), f"{r['ci95_half']:.2f}")
            put(macro_name("coh", *kbase, "cd"), f"{r['cohens_d']:+.2f}")
            if np.isfinite(r["sub_mean"]):
                prec = 3 if r.dataset == "housing" else 2
                put(macro_name("coh", *kbase, "sub"), f"{r['sub_mean']:+.{prec}f}")

    geo = P_cc[P_cc.pattern == "geo_clustered"]
    put(macro_name("coh", "cc", "geosig"), str(int((geo["p_holm"] < 0.05).sum())))
    put(macro_name("coh", "cc", "nonlinwins"), str(int(((P_cc.family != "linear") & (P_cc["mean"] > 0) & (P_cc["p_holm"] < 0.05)).sum())))

    abl_methods = ["cmr_tilt0", "cmr_tilt0.25", "cmr_tilt0.5", "cmr", "cmr_tilt2.0", "cmr_nodp"]
    cop_u = C[C.method == "copula"].set_index(["dataset", "pattern", "family", "seed"])["util"]
    abl_rows = []
    for m in abl_methods:
        mu = C[C.method == m].set_index(["dataset", "pattern", "family", "seed"])["util"]
        diff = (mu - cop_u.loc[mu.index]).dropna()
        for (d, p, f), x in diff.groupby(level=[0, 1, 2]):
            s = CS.paired_summary(x.values)
            abl_rows.append(dict(method=m, dataset=d, pattern=p, family=f) | s)
    ABL = pd.DataFrame(abl_rows)
    ABL.to_csv(os.path.join(summary_dir, "cohort_ablation.csv"), index=False)

    for _, r in ABL.iterrows():
        mtag = r.method.replace(".", "").replace("_", "")
        put(macro_name("coh", "abl", r.dataset, r.pattern.replace("_", ""), r.family, mtag), f"{r['mean']:+.2f}")

    # Table 1: Controlled cohort study (30 cells)
    lines = [
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Dataset & Pattern & Family & \multicolumn{3}{c}{Primary: CMR $-$ Copula} & CMR $-$ Retr. & Cop. $-$ Retr. & MDE$_{80}$ \\",
        r"\cmidrule(lr){4-6}",
        r" & & & $\Delta$util (pp) & $d_z$ & $p_{\text{Holm}}$ & $\Delta$util (pp) & $\Delta$util (pp) & (pp) \\",
        r"\midrule",
    ]
    pat_order = ["random", "label_skewed", "feature_skewed", "geo_clustered"]
    fam_order = ["linear", "forest", "mlp"]
    for di, d in enumerate(["adult", "creditcard", "housing"]):
        if di > 0:
            lines.append(r"\midrule")
        for p in pat_order:
            for f in fam_order:
                rc = P_cc[(P_cc.dataset == d) & (P_cc.pattern == p) & (P_cc.family == f)]
                if rc.empty:
                    continue
                rc = rc.iloc[0]
                rr = P_cr[(P_cr.dataset == d) & (P_cr.pattern == p) & (P_cr.family == f)].iloc[0]
                rk = P_kr[(P_kr.dataset == d) & (P_kr.pattern == p) & (P_kr.family == f)].iloc[0]
                star = r"$^*$" if rc.p_holm < 0.05 else ""
                ph = r"$<0.001$" if rc.p_holm < 0.001 else f"{rc.p_holm:.3f}"
                c_str = "$" + f"{rc['mean']:+.2f}" + r" \pm " + f"{rc['ci95_half']:.2f}$" + star
                d_str = "$" + f"{rc['cohens_d']:+.2f}$"
                r_str = "$" + f"{rr['mean']:+.2f}" + r" \pm " + f"{rr['ci95_half']:.2f}$"
                k_str = "$" + f"{rk['mean']:+.2f}" + r" \pm " + f"{rk['ci95_half']:.2f}$"
                lines.append(f"{DS[d]} & {PAT_SHORT[p]} & {FAM[f]} & {c_str} & {d_str} & {ph} & {r_str} & {k_str} & {rc['mde80']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write_fn(os.path.join(gen_dir, "tab_cohort_study.tex"), "\n".join(lines) + "\n")

    # Table 2: Tilt-strength ablation
    abl_lines = [
        r"\begin{tabular}{lllrrrrrr}",
        r"\toprule",
        r"Dataset & Pattern & Family & $\alpha{=}0$ & $\alpha{=}0.25$ & $\alpha{=}0.5$ & $\alpha{=}1.0$ & $\alpha{=}2.0$ & Oracle \\",
        r" & & & (counts) & (DP) & (DP) & (CMR) & (DP) & (no DP) \\",
        r"\midrule",
    ]
    key_cells = [
        ("adult", "label_skewed", "linear"), ("adult", "label_skewed", "mlp"),
        ("adult", "feature_skewed", "linear"), ("adult", "random", "mlp"),
        ("creditcard", "label_skewed", "linear"), ("creditcard", "feature_skewed", "linear"),
        ("housing", "label_skewed", "linear"), ("housing", "feature_skewed", "linear"),
        ("housing", "feature_skewed", "mlp"), ("housing", "geo_clustered", "forest"),
        ("housing", "geo_clustered", "linear"), ("housing", "random", "linear"),
    ]
    for d, p, f in key_cells:
        vals = []
        for m in abl_methods:
            x = ABL[(ABL.dataset == d) & (ABL.pattern == p) & (ABL.family == f) & (ABL.method == m)].iloc[0]
            vals.append("$" + f"{x['mean']:+.2f}$")
        abl_lines.append(f"{DS[d]} & {PAT_SHORT[p]} & {FAM[f]} & " + " & ".join(vals) + " \\\\")
    abl_lines += [r"\bottomrule", r"\end{tabular}"]
    write_fn(os.path.join(gen_dir, "tab_cohort_ablation.tex"), "\n".join(abl_lines) + "\n")


def cohort_study_figures(summary_dir, figdir):
    cs_csv = os.path.join(summary_dir, "cohort_study.csv")
    ab_csv = os.path.join(summary_dir, "cohort_ablation.csv")
    if not (os.path.exists(cs_csv) and os.path.exists(ab_csv)):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    CS_df = pd.read_csv(cs_csv)
    AB_df = pd.read_csv(ab_csv)

    # Figure 4: Primary comparison CMR - Copula paired 95% CIs across all 30 cells
    P = CS_df[CS_df.comparison == "cmr_vs_copula"]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.6), sharey=False)
    pat_order = ["random", "label_skewed", "feature_skewed", "geo_clustered"]
    pat_lbl = {"random": "Random", "label_skewed": "Label-skew", "feature_skewed": "Feature-skew", "geo_clustered": "Geo-cluster"}
    fam_cols = {"linear": "#1b7837", "forest": "#2b83ba", "mlp": "#d7191c"}
    fam_off = {"linear": -0.22, "forest": 0.0, "mlp": 0.22}
    for ax, d in zip(axes, ["adult", "creditcard", "housing"]):
        sub = P[P.dataset == d]
        pats = [p for p in pat_order if p in sub.pattern.values]
        ax.axvline(0.0, color="#666666", lw=0.8, ls="--")
        for pi, p in enumerate(pats):
            for fam in ["linear", "forest", "mlp"]:
                r = sub[(sub.pattern == p) & (sub.family == fam)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = pi + fam_off[fam]
                sig = r.p_holm < 0.05
                ax.errorbar(
                    r["mean"], y, xerr=r["ci95_half"],
                    fmt="o",
                    mfc=fam_cols[fam] if sig else "white",
                    mec=fam_cols[fam], ecolor=fam_cols[fam],
                    ms=4.5, elinewidth=1.2, capsize=2.2,
                    label=FAM[fam] if (d == "adult" and pi == 0) else None,
                )
        ax.set_yticks(range(len(pats)), [pat_lbl[p] for p in pats])
        ax.invert_yaxis()
        ax.set_xlabel(r"$\Delta$ utility: CMR $-$ Copula (pp)")
        ax.set_title(DS[d])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5, frameon=False)
    fig.suptitle(r"Controlled 5% cohort study (20 seeds, discrete sampler; filled = Holm $p<0.05$)", fontsize=8.5, y=0.99)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(os.path.join(figdir, "cohort_study.pdf"))
    fig.savefig(os.path.join(figdir, "cohort_study.png"), dpi=200)
    plt.close(fig)

    # Figure 5: Tilt-strength ablation exposing the 3 mechanistic regimes
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0))
    xs = [0.0, 0.25, 0.5, 1.0, 2.0]
    m_order = ["cmr_tilt0", "cmr_tilt0.25", "cmr_tilt0.5", "cmr", "cmr_tilt2.0"]
    panels = [
        ("A. Label-skewed (counts drive gain)", [
            ("housing", "label_skewed", "linear", "Housing Linear", "#1b7837"),
            ("adult", "label_skewed", "linear", "Adult Linear", "#2b83ba"),
            ("creditcard", "label_skewed", "linear", "Credit-Card Linear", "#7570b3"),
        ]),
        ("B. Housing feature-skewed (tilt collapse)", [
            ("housing", "feature_skewed", "linear", "Housing Linear", "#1b7837"),
            ("housing", "feature_skewed", "mlp", "Housing MLP", "#d7191c"),
            ("housing", "feature_skewed", "forest", "Housing RF", "#2b83ba"),
        ]),
        ("C. Random control (DP noise tax)", [
            ("adult", "random", "mlp", "Adult MLP", "#d7191c"),
            ("housing", "random", "linear", "Housing Linear", "#1b7837"),
            ("adult", "random", "linear", "Adult Linear", "#2b83ba"),
        ]),
    ]
    for ax, (title, series) in zip(axes, panels):
        ax.axhline(0.0, color="#666666", lw=0.8, ls="--")
        for d, p, f, lbl, col in series:
            ys, es = [], []
            for m in m_order:
                r = AB_df[(AB_df.dataset == d) & (AB_df.pattern == p) & (AB_df.family == f) & (AB_df.method == m)].iloc[0]
                ys.append(r["mean"])
                es.append(r["ci95_half"])
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=3.5, lw=1.2, capsize=2, color=col, label=lbl)
            ro = AB_df[(AB_df.dataset == d) & (AB_df.pattern == p) & (AB_df.family == f) & (AB_df.method == "cmr_nodp")].iloc[0]
            ax.errorbar([2.35], [ro["mean"]], yerr=[ro["ci95_half"]], marker="D", ms=4.0, color=col, capsize=2, ls="none")
        ax.set_xticks([0.0, 0.5, 1.0, 2.0, 2.35], ["0", "0.5", "1.0", "2.0", "noDP"])
        ax.set_xlabel(r"Tilt strength $\alpha$ (diamond = exact oracle)")
        ax.set_ylabel(r"$\Delta$ util vs. Copula (pp)")
        ax.set_title(title, fontsize=8)
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "tilt_ablation.pdf"))
    fig.savefig(os.path.join(figdir, "tilt_ablation.png"), dpi=200)
    plt.close(fig)

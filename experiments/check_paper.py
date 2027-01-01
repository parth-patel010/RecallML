"""Automatic cross-checks between results CSVs and the paper.

1. Every \\R... macro used in paper/recallml.tex is defined in paper/generated/numbers.tex.
2. No hand-typed result numbers: decimal literals in the paper body (outside generated
   tables and macros) must be in an allow-list of design constants from configs/main.json.
3. Re-derive a sample of macros directly from results/raw/main.csv and compare.
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def expand(path):
    t = open(path).read()
    def rep(m):
        f = m.group(1)
        if f.startswith("generated/"):
            return ""          # generated tables are produced from the CSVs; skip literal check
        f = os.path.join(ROOT, "paper", f if f.endswith(".tex") else f + ".tex")
        return expand(f) if os.path.exists(f) else ""
    return re.sub(r"\\input\{([^}]*)\}", rep, t)


tex = expand(os.path.join(ROOT, "paper/recallml.tex"))
nums = open(os.path.join(ROOT, "paper/generated/numbers.tex")).read() + open(os.path.join(ROOT, "paper/generated/rag_numbers.tex")).read()
defined = set(re.findall(r"\\newcommand\{(\\R[A-Za-z]+)\}", nums))
used = set(re.findall(r"(\\R[A-Z][A-Za-z]+)", tex))
missing = sorted(used - defined)
ok = True
if missing:
    print("UNDEFINED MACROS:", missing)
    ok = False
print(f"[1] macros used: {len(used)}, defined: {len(defined)}, missing: {len(missing)}")

# 2. hand-typed decimals
body = tex.split("\\begin{document}")[1]
body = re.sub(r"(?<!\\)%.*", "", body)
body = re.sub(r"\d+\.\d+\\(linewidth|textwidth)", "", body)          # layout widths
body = re.sub(r"\\(cite|citep|citet)(\[[^\]]*\])*\{[^}]*\}", "", body)   # incl. locators, e.g. [Thm.~2.13]
body = re.sub(r"\\(cite|citep|citet|ref|label|eqref|input|includegraphics|url|href)\{[^}]*\}", "", body)
cfg = json.load(open(os.path.join(ROOT, "configs/main.json")))
allow = {"0.5", "0.25", "1.0", "4.0", "0.95", "0.1", "0.05", "0.01", "2.0", "1e-3", "1e-4", "1e-5", "0.99", "1.25", "2.5",
         "3.2",   # Llama 3.2: a model name
         "0.17"}  # 0.17%: fraud rate of the source ULB dataset (data fact, not a result)
decs = re.findall(r"(?<![\w.\\])(\d+\.\d+)(?![\w.])", body)
bad = sorted(set(d for d in decs if d not in allow))
if bad:
    print("[2] decimal literals not in allow-list (check they are not results):", bad)
    ok = False
else:
    print(f"[2] decimal literals in body: {len(decs)}, all in design-constant allow-list")

# 3. spot re-derivation
df = pd.read_csv(os.path.join(ROOT, os.environ.get("RECALLML_RAW", "results/raw"), "main.csv"))
mac = json.load(open(os.path.join(ROOT, "results/summary/numbers.json")))
checks = 0
for (d, f, c, m) in [("creditcard", "forest", "cluster", "rs_cmr_retrain"), ("creditcard", "forest", "cluster", "retrain"),
                     ("adult", "forest", "medium", "original"), ("adult", "mlp", "medium", "scrub"),
                     ("housing", "linear", "medium", "exact_suffstat")]:
    x = df[(df.dataset == d) & (df.family == f) & (df.config == c) & (df.method == m)]
    key = "\\R" + "".join(p.capitalize() for p in [d, f, c, m.replace("_", ""), "lira"])
    for a, b in {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}.items():
        key = key.replace(a, b)
    if key in mac and len(x):
        v = float(mac[key])
        if abs(v - x.mia_lira_auc.mean()) > 5e-4:
            print("MISMATCH", key, v, x.mia_lira_auc.mean())
            ok = False
        checks += 1
# 3b. independent re-derivation of paired utility deltas and cohort utility for every cell used in the text
DIG = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine", "_": "", ".": ""}
def mname(*parts):
    k = "\\R" + "".join(p.capitalize() for p in parts)
    for a, b in DIG.items():
        k = k.replace(a, b)
    return k
df["u"] = np.where(df.task == "binary", 100 * df.test_acc, 100 * df.test_r2)
ref = df[df.method == "retrain"].set_index(["dataset", "family", "config", "seed"])
for (d, f, c, m), x in df.groupby(["dataset", "family", "config", "method"]):
    k = mname(d, f, c, m, "dutil")
    if k in used:
        r = ref.loc[[(d, f, c, s_) for s_ in x.seed]]
        v = float(np.mean(x.u.values - r.u.values))
        if abs(v - float(mac[k])) > 6e-3:
            print("MISMATCH", k, mac[k], v)
            ok = False
        checks += 1
    k3 = mname(d, f, c, m, "lira")
    if k3 in used:
        if abs(x.mia_lira_auc.mean() - float(mac[k3])) > 6e-4:
            print("MISMATCH", k3, mac[k3], x.mia_lira_auc.mean())
            ok = False
        checks += 1
    k2 = mname(d, f, c, m, "sub")
    if k2 in used:
        v2 = x.sub_rmse.mean() if d == "housing" else 100 * x.sub_acc.mean()
        if abs(v2 - float(mac[k2])) > (6e-4 if d == "housing" else 6e-2):
            print("MISMATCH", k2, mac[k2], v2)
            ok = False
        checks += 1
# 3c. spot re-derivation from stronger-attacks CSV when present
atk_csv = os.path.join(ROOT, "results/raw_attacks/attacks.csv")
if os.path.exists(atk_csv):
    adf = pd.read_csv(atk_csv)
    if mac.get("\\RAtkNruns") != f"{len(adf):,}".replace(",", "{,}"):
        print("MISMATCH \\RAtkNruns", mac.get("\\RAtkNruns"), len(adf))
        ok = False
    checks += 1
    fo = adf[(adf.family == "forest") & (adf.config == "medium") & (adf.method == "original")].groupby("dataset").on64_auc.mean()
    if abs(fo.max() - float(mac["\\RAtkForestOriginalOnSixFourMax"])) > 6e-4:
        print("MISMATCH \\RAtkForestOriginalOnSixFourMax", mac["\\RAtkForestOriginalOnSixFourMax"], fo.max())
        ok = False
    checks += 1
# 3d. spot re-derivation from controlled cohort-study CSV when present
coh_csv = os.path.join(ROOT, "results/raw_cohort/cohort.csv")
if os.path.exists(coh_csv):
    cdf = pd.read_csv(coh_csv)
    if mac.get("\\RCohNruns") != f"{len(cdf):,}".replace(",", "{,}"):
        print("MISMATCH \\RCohNruns", mac.get("\\RCohNruns"), len(cdf))
        ok = False
    checks += 1
    if mac.get("\\RCohNseeds") != str(int(cdf.seed.nunique())):
        print("MISMATCH \\RCohNseeds", mac.get("\\RCohNseeds"), cdf.seed.nunique())
        ok = False
    checks += 1
    cdf["u"] = np.where(cdf.task == "binary", 100.0 * cdf.test_acc, 100.0 * cdf.test_r2)
    hfl_cmr = cdf[(cdf.dataset == "housing") & (cdf.pattern == "feature_skewed") & (cdf.family == "linear") & (cdf.method == "cmr")].set_index("seed").u
    hfl_cop = cdf[(cdf.dataset == "housing") & (cdf.pattern == "feature_skewed") & (cdf.family == "linear") & (cdf.method == "copula")].set_index("seed").u
    v_hfl = float((hfl_cmr - hfl_cop).mean())
    if abs(v_hfl - float(mac["\\RCohCcHousingFeatureskewedLinearD"])) > 6e-3:
        print("MISMATCH \\RCohCcHousingFeatureskewedLinearD", mac["\\RCohCcHousingFeatureskewedLinearD"], v_hfl)
        ok = False
    checks += 1
    cfl_cmr = cdf[(cdf.dataset == "creditcard") & (cdf.pattern == "feature_skewed") & (cdf.family == "linear") & (cdf.method == "cmr")].set_index("seed").u
    cfl_cop = cdf[(cdf.dataset == "creditcard") & (cdf.pattern == "feature_skewed") & (cdf.family == "linear") & (cdf.method == "copula")].set_index("seed").u
    v_cfl = float((cfl_cmr - cfl_cop).mean())
    if abs(v_cfl - float(mac["\\RCohCcCreditcardFeatureskewedLinearD"])) > 6e-3:
        print("MISMATCH \\RCohCcCreditcardFeatureskewedLinearD", mac["\\RCohCcCreditcardFeatureskewedLinearD"], v_cfl)
        ok = False
    checks += 1
# 3e. the RAG section: re-derive the headline counts from the verdicts, without experiments/rag_numbers.py
rag = json.load(open(os.path.join(ROOT, "benchmarks/rag_deletion/results/report.json")))
pub = pd.DataFrame(rag["published"]).outcome
kn = pd.DataFrame(rag["known"]).query("joint_rule and share == 0").verdict
for k, v in {"PubN": len(pub), "PubSurvived": pub.isin(["repeats answers", "still knows"]).sum(), "PubClean": (pub == "clean").sum(),
             "KnownCleanN": len(kn), "KnownCleanJoint": (kn == "leakage_detected").sum()}.items():
    if f"\\newcommand{{\\RRag{k}}}{{{v}}}" not in nums:
        print("MISMATCH RRag" + k, v)
        ok = False
    checks += 1
print(f"[3] re-derived {checks} macros from raw CSV: {'OK' if ok else 'see above'}")
sys.exit(0 if ok else 1)

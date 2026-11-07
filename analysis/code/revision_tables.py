"""Tables: T1 descriptives + T2 Welch-ANOVA omnibus + Games-Howell contrasts (run-level)."""
import os
import itertools
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import studentized_range

BASE = "/Users/sonyalee/Documents/programming/sim"
DATA = os.path.join(BASE, "analysis/data")
run = pd.read_csv(os.path.join(DATA, "revision_run_level_main.csv"))

METRICS = ["vwap", "completion", "spoilage", "clearance"]

def t_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    m = x.mean()
    sd = x.std(ddof=1)
    med = np.median(x)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
    return n, m, sd, med, m - h, m + h

t1 = []
for g in [0, 1, 2]:
    for met in METRICS:
        vals = run.loc[run.group == g, met].dropna().values
        n, m, sd, med, lo, hi = t_ci(vals)
        t1.append({"group": g, "metric": met, "N_runs": n, "mean": m, "SD": sd,
                   "median": med, "CI95_low": lo, "CI95_high": hi})
t1 = pd.DataFrame(t1)


def _round_t1(df):
    """Publication rounding: VWAP/spoilage 1dp, rates 3dp; median follows metric."""
    df = df.copy()
    for i, r in df.iterrows():
        if r["metric"] in ("vwap", "spoilage"):
            for c in ("mean", "SD", "median", "CI95_low", "CI95_high"):
                df.loc[i, c] = round(float(r[c]), 1)
        else:  # completion, clearance: proportions
            for c in ("mean", "SD", "median", "CI95_low", "CI95_high"):
                df.loc[i, c] = round(float(r[c]), 3)
    return df


t1.to_csv(os.path.join(DATA, "revision_Table1_descriptives_raw.csv"), index=False)
t1_pub = _round_t1(t1)
t1_pub.to_csv(os.path.join(DATA, "revision_Table1_descriptives.csv"), index=False)

def _welch_anova(*samples):
    """Welch one-way ANOVA. Returns F, df1, df_num-int, df_denom, p."""
    k = len(samples)
    ns = np.array([len(s) for s in samples], dtype=float)
    means = np.array([s.mean() for s in samples], dtype=float)
    var = np.array([s.var(ddof=1) for s in samples], dtype=float)
    w = ns / var
    W = w.sum()
    grand = (w * means).sum() / W
    F_num = ((w * (means - grand) ** 2).sum()) / (k - 1)
    lam = ((1 - w / W) ** 2 / (ns - 1)).sum()
    F_den = 1 + (2 * (k - 2) / (k ** 2 - 1)) * lam
    F = F_num / F_den
    df1 = k - 1
    df2 = (k ** 2 - 1) / (3 * lam)
    p = stats.f.sf(F, df1, df2)
    return F, df1, df2, p


def _games_howell(groups, alpha=0.05):
    """Games-Howell all-pairs. groups: dict label->array.
    Returns dict (a,b)->{diff, lo, hi, p} with diff = mean_a - mean_b,
    family-wise CIs/p via studentized range, per-pair Welch df."""
    labels = sorted(groups)
    k = len(labels)
    out = {}
    for a, b in itertools.combinations(labels, 2):
        xa, xb = groups[a], groups[b]
        na, nb = len(xa), len(xb)
        ma, mb = xa.mean(), xb.mean()
        va, vb = xa.var(ddof=1), xb.var(ddof=1)
        diff = ma - mb
        se = np.sqrt(va / na + vb / nb)
        # Welch-Satterthwaite df for this pair
        df = (va / na + vb / nb) ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        qcrit = studentized_range.ppf(1 - alpha, k, df)
        h = qcrit * se / np.sqrt(2)
        # adjusted p: invert studentized range CDF at observed q
        qobs = abs(diff) / se * np.sqrt(2)
        p = 1 - studentized_range.cdf(qobs, k, df)
        out[(a, b)] = {"diff": diff, "lo": diff - h, "hi": diff + h, "p": p}
        out[(b, a)] = {"diff": -diff, "lo": -(diff + h), "hi": -(diff - h), "p": p}
    return out


rows = []
for met in METRICS:
    groups = {}
    for g in [0, 1, 2]:
        groups[g] = run.loc[run.group == g, met].dropna().values.astype(float)
    # --- omnibus: Welch one-way ANOVA (unequal variances) ---
    F, df1, df2, p_omni = _welch_anova(*groups.values())
    cell = {"metric": met, "ANOVA_F": F,
            "ANOVA_df": f"{int(df1)},{df2:.1f}", "ANOVA_p": p_omni}
    # --- contrasts: Games-Howell, family-wise CIs + adjusted p ---
    gh = _games_howell(groups)
    for (a, b) in [(1, 0), (2, 1), (2, 0)]:  # G1-G0, G2-G1, G2-G0
        r = gh[(a, b)]
        tag = f"G{a}-G{b}"
        cell[f"{tag}_diff"] = r["diff"]
        cell[f"{tag}_CI95_low"] = r["lo"]
        cell[f"{tag}_CI95_high"] = r["hi"]
        cell[f"{tag}_p"] = r["p"]
    rows.append(cell)
t2 = pd.DataFrame(rows, columns=["metric", "ANOVA_F", "ANOVA_df", "ANOVA_p",
    "G1-G0_diff", "G1-G0_CI95_low", "G1-G0_CI95_high", "G1-G0_p",
    "G2-G1_diff", "G2-G1_CI95_low", "G2-G1_CI95_high", "G2-G1_p",
    "G2-G0_diff", "G2-G0_CI95_low", "G2-G0_CI95_high", "G2-G0_p"])
t2.to_csv(os.path.join(DATA, "revision_Table2_ANOVA_GH_raw.csv"), index=False)


def _round_t2(df):
    """Publication rounding for T2 wide: F 1dp; diffs/CI like T1;
    p-values: 3dp unless < .001 (report as <.001)."""
    df = df.copy()
    df["ANOVA_F"] = df["ANOVA_F"].round(1)
    for i, r in df.iterrows():
        prec = 1 if r["metric"] in ("vwap", "spoilage") else 3
        for c in [c for c in df.columns if "_diff" in c or "_CI95" in c]:
            df.loc[i, c] = round(float(r[c]), prec)
    for c in [c for c in df.columns if c == "ANOVA_p" or c.endswith("_p")]:
        df[c] = df[c].apply(lambda p: "<.001" if float(p) < 0.001 else round(float(p), 3))
    return df


t2_pub = _round_t2(t2)
t2_pub.to_csv(os.path.join(DATA, "revision_Table2_ANOVA_GH.csv"), index=False)

# LaTeX helpers (no jinja2 dependency)
def df_to_latex(df, path):
    with open(path, "w") as f:
        f.write(df.to_csv(index=False))
        f.write("\n% LaTeX:\n")
        cols = list(df.columns)
        f.write("\\begin{tabular}{" + "l" * 1 + "c" * (len(cols) - 1) + "}\n\\hline\n")
        f.write(" & ".join(cols) + " \\\\\n\\hline\n")
        for _, r in df.iterrows():
            f.write(" & ".join(str(x) for x in r.values) + " \\\\\n")
        f.write("\\hline\n\\end{tabular}\n")
df_to_latex(t1_pub, os.path.join(DATA, "revision_Table1.tex"))
df_to_latex(t2_pub, os.path.join(DATA, "revision_Table2.tex"))
print(t1_pub.to_string())
print(t2_pub.to_string())

"""Publication-ready figures: 4 violins (run-level) + cumulative agreement line."""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

BASE = "/Users/sonyalee/Documents/programming/sim"
DATA = os.path.join(BASE, "analysis/data")
PLOT = os.path.join(BASE, "analysis/plots")
PNG = os.path.join(BASE, "analysis/PNGplots")
os.makedirs(PLOT, exist_ok=True)
os.makedirs(PNG, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linestyle": "--",
})
PAL = {0: "#4477AA", 1: "#66CCEE", 2: "#228833"}
GROUP_LABELS = {0: "G0\nasymmetric", 1: "G1\nasymmetric", 2: "G2\nsymmetric"}

run = pd.read_csv(os.path.join(DATA, "revision_run_level_main.csv"))
cum = pd.read_csv(os.path.join(DATA, "revision_cumulative_main.csv"))

def mean_ci(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    m = x.mean() if n else np.nan
    if n < 2:
        return m, m, m, n
    se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    return m, m - h, m + h, n

def violin(metric, ylabel, fname):
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    order = [0, 1, 2]
    plot_df = run[["group", metric]].dropna().copy()
    plot_df["glabel"] = plot_df["group"].map(GROUP_LABELS)
    gorder = [GROUP_LABELS[g] for g in order]
    # clean violin: no inner box, thin line
    sns.violinplot(data=plot_df, x="glabel", y=metric, order=gorder, hue="glabel",
                   palette=[PAL[g] for g in order], inner=None, legend=False,
                   linewidth=1.2, saturation=0.7, alpha=0.9, ax=ax)
    # overlay run dots + mean±95% CI only (stats live in Table 1)
    for i, g in enumerate(order):
        vals = run.loc[run.group == g, metric].dropna().values
        m, lo, hi, n = mean_ci(vals)
        xj = np.random.default_rng(0).normal(i, 0.07, size=len(vals))
        ax.scatter(xj, vals, s=20, color="black", alpha=0.5, zorder=3, linewidths=0)
        ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="D", color="black",
                    ecolor="black", elinewidth=1.5, capsize=4, ms=5, zorder=4)
    ax.set_xlabel("Information condition")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{ylabel} by information condition")
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT, fname + ".pdf"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PNG, fname + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

violin("vwap", "Transaction price ($/unit)", "Rev_VWAP")
violin("completion", "Completion rate", "Rev_Completion")
violin("spoilage", "Spoilage (units)", "Rev_Spoilage")
violin("clearance", "Clearance rate", "Rev_Clearance")

# cumulative agreement line
fig, ax = plt.subplots(figsize=(8, 5))
for g in [0, 1, 2]:
    sub = cum[cum.group == g]
    rounds = sorted(sub["round"].unique())
    means, los, his = [], [], []
    for r in rounds:
        vals = sub.loc[sub["round"] == r, "cum_completion"].values
        m, lo, hi, n = mean_ci(vals)
        means.append(m); los.append(lo); his.append(hi)
    means, los, his = map(np.array, (means, los, his))
    ax.plot(rounds, means, marker="o", ms=4, lw=2, color=PAL[g],
            label=f"{GROUP_LABELS[g].replace(chr(10),' ')} (n=30 runs)")
    ax.fill_between(rounds, los, his, color=PAL[g], alpha=0.18)
ax.set_xlabel("Negotiation round")
ax.set_ylabel("Cumulative completion")
ax.set_title("Cumulative agreement by round")
ax.set_xticks(range(1, 11))
ax.legend(frameon=True, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "Rev_CumulativeAgreement.pdf"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PNG, "Rev_CumulativeAgreement.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("figures done")

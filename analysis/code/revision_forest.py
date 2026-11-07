"""Robustness VWAP-only grouped means."""
import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

BASE = "/Users/sonyalee/Documents/programming/sim"
DATA = os.path.join(BASE, "analysis/data")
PLOT = os.path.join(BASE, "analysis/plots")
PNG = os.path.join(BASE, "analysis/PNGplots")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.spines.top": False, "axes.spines.right": False,
})
rob = pd.read_csv(os.path.join(DATA, "revision_run_level_robustness.csv"))
ORDER = ["main_decay95_temp7_Qwen", "decay90", "decay99", "temp3", "temp5",
         "DeepSeek-V3", "GLM-4-32B"]
LABELS = {"main_decay95_temp7_Qwen": "Main\n(n=30/arm)",
          "decay90": "Decay 0.90\n(n=3/arm)", "decay99": "Decay 0.99\n(n=3/arm)",
          "temp3": "Temp 0.3\n(n=3/arm)", "temp5": "Temp 0.5\n(n=3/arm)",
          "DeepSeek-V3": "DeepSeek-V3\n(n=3/arm)", "GLM-4-32B": "GLM-4-32B\n(n=3/arm)"}
COL = {1: "#66CCEE", 2: "#228833"}

def mean_ci(x):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    m = x.mean()
    if n < 2:
        return m, m, m, n
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return m, m - h, m + h, n

fig, ax = plt.subplots(figsize=(10, 5))
xs = np.arange(len(ORDER))
w = 0.36
rows = []
for g in [1, 2]:
    ms, los, his = [], [], []
    for cond in ORDER:
        vals = rob.loc[(rob.condition == cond) & (rob.group == g), "vwap"].values
        m, lo, hi, n = mean_ci(vals)
        ms.append(m); los.append(lo); his.append(hi)
        rows.append({"condition": cond, "group": g, "N": n, "mean_vwap": m,
                     "CI_low": lo, "CI_high": hi})
    ms, los, his = map(np.array, (ms, los, his))
    off = -w / 2 if g == 1 else w / 2
    ax.errorbar(xs + off, ms, yerr=[ms - los, his - ms], fmt="o", ms=6,
                color=COL[g], ecolor="black", elinewidth=1.3, capsize=4,
                label=f"G{g} ({'asymmetric' if g == 1 else 'symmetric'})")
pd.DataFrame(rows).to_csv(os.path.join(DATA, "revision_forest_data.csv"), index=False)
ax.set_xticks(xs)
ax.set_xticklabels([LABELS[c] for c in ORDER])
ax.set_ylabel("Transaction price ($/unit)")
ax.set_title("VWAP by condition, G1 vs G2")
ax.legend(frameon=True, fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "Rev_Forest_Robustness.pdf"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PNG, "Rev_Forest_Robustness.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("forest (VWAP-only) done")

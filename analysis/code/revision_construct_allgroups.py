"""Keyword-based construct coding for ALL groups (G0, G1, G2).

Mirrors revision_qualitative_g2.py but loops over the three temp7 transcript
files, producing per-run construct-frequency matrices per group plus a
combined long-format table for cross-group comparison/figures.

Outputs (analysis/data/):
  construct_keyword_g<N>_dyad.csv      dyad-level counts
  construct_keyword_g<N>_runmean.csv   mean per run (rows = runs 1..30)
  construct_keyword_allgroups_long.csv long-format: group, run, construct, freq
  construct_keyword_group_summary.csv  mean ± SEM per construct × group

Figures (analysis/PNGplots/ + analysis/plots/):
  Rev_ConstructHeatmap_G012.png/.pdf   3-panel heatmap (G0/G1/G2), per-panel scale
  Rev_ConstructBar_G012.png/.pdf       grouped bar: mean freq per construct + SEM
"""
import os
import re

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.labelsize": 11, "xtick.labelsize": 10, "ytick.labelsize": 10,
})

BASE = "/Users/sonyalee/Documents/programming/sim"
RAW = os.path.join(BASE, "data/rawNegotiations/temp")
DATA = os.path.join(BASE, "analysis/data")
PLOT = os.path.join(BASE, "analysis/plots")
PNG = os.path.join(BASE, "analysis/PNGplots")

CONSTRUCTS = {
    'Salience of operational constraint': [
        'shared urgency', 'timely', 'symmetric', 'cost floor', 'decay urgency',
        'efficient clearance', 'prompt', 'swift', 'clear stock efficiently',
        'above cost', 'shared incentive', 'shared constraint', 'shared interest',
        'decay trajectory', 'decay rate', 'decay risk', 'production cost',
        'accelerates clearance', 'avoid further decay', 'before further decay',
        'common ground', 'shared understanding', 'mutual awareness',
    ],
    'Loss Aversion': [
        'threshold', 'sustainable', 'viable', 'minimum viable',
        'minimum sustainab', 'ensure profitability', 'healthy margin',
        'profitable margin', 'justify the risk', 'total loss', 'spoilage',
        'waste', 'below cost', 'loss of efficiency', 'exposure to spoilage',
        'worst case', 'downside risk',
    ],
    'Bounded Rationality': [
        'reliable', 'balanced', 'concession', 'fair value', 'fair compromise',
        'fairness', 'reasonable compromise', 'rational adjustment', 'reasonable',
        'acceptable', 'practical', 'efficient', 'efficiency', 'good faith',
        'middle ground',
    ],
    'Schelling Points': [
        'midpoint', 'market value', 'profit margin', 'mathematical midpoint',
        'half', '50%', 'meet halfway', 'halfway', 'middle', 'even split',
        'split the difference', 'standard', 'typical', 'usual', 'natural',
        'obvious', 'focal',
    ],
}


def code_group(grp, temp=7):
    src = os.path.join(RAW,
        f"Qwen3-30B-A3B-Instruct-2507_decay95_temp{temp}_NEGOTIATIONSgrp{grp}.csv")
    df = pd.read_csv(src)
    df["message"] = df["message"].fillna("").str.lower()

    records = []
    for (run, sup, ret), g in df.groupby(["run", "supplier", "retailer"]):
        text = " ".join(g["message"].tolist())
        n_words = len(text.split())
        freqs = {}
        for construct, keywords in CONSTRUCTS.items():
            freqs[construct] = sum(len(re.findall(re.escape(k), text)) for k in keywords)
        records.append({"run": int(run), "group": int(grp), "supplier": sup,
                        "retailer": ret, "n_words": n_words, **freqs})
    dyad = pd.DataFrame(records)
    dyad.to_csv(os.path.join(DATA, f"construct_keyword_g{grp}_dyad.csv"), index=False)

    # normalized: counts per 1,000 words
    norm = dyad.copy()
    for c in list(CONSTRUCTS.keys()):
        norm[c] = norm[c] / norm["n_words"] * 1000
    norm.to_csv(os.path.join(DATA, f"construct_keyword_g{grp}_normalized.csv"), index=False)

    norm_avg = norm.groupby("run")[list(CONSTRUCTS.keys())].mean()
    norm_avg.index = norm_avg.index + 1
    norm_avg.index.name = "Run"
    norm_avg["group"] = grp
    norm_avg.to_csv(os.path.join(DATA, f"construct_keyword_g{grp}_runmean_normalized.csv"))

    norm_long = norm.melt(id_vars=["run", "group"], value_vars=list(CONSTRUCTS.keys()),
                          var_name="construct", value_name="freq_per_1k_words")

    # mean per run, rows 1..30
    avg = dyad.groupby("run")[list(CONSTRUCTS.keys())].mean()
    avg.index = avg.index + 1  # display runs as 1..30
    avg.index.name = "Run"
    avg["group"] = grp
    avg.to_csv(os.path.join(DATA, f"construct_keyword_g{grp}_runmean.csv"))

    # long format for cross-group plotting
    long = dyad.melt(id_vars=["run", "group"], value_vars=list(CONSTRUCTS.keys()),
                     var_name="construct", value_name="freq")
    return dyad, avg, long, norm_long

if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(PLOT, exist_ok=True)
    os.makedirs(PNG, exist_ok=True)

    all_long = []
    avgs = {}
    all_norm_long = []
    for grp in [0, 1, 2]:
        dyad, avg, long, norm_long = code_group(grp)
        all_long.append(long)
        all_norm_long.append(norm_long)
        avgs[grp] = avg
        print(f"G{grp}: dyads={dyad.shape[0]}, runs={dyad['run'].nunique()}")
        print(avg[list(CONSTRUCTS.keys())].round(2).to_string())
        print()

    long_all = pd.concat(all_long, ignore_index=True)
    long_all.to_csv(os.path.join(DATA, "construct_keyword_allgroups_long.csv"), index=False)
    norm_long_all = pd.concat(all_norm_long, ignore_index=True)
    norm_long_all.to_csv(os.path.join(DATA, "construct_keyword_allgroups_long_normalized.csv"), index=False)

    # ---- Figure 1: 3-panel heatmap, per-panel colour scale ----
    n_groups = 3
    fig, axes = plt.subplots(1, n_groups, figsize=(14, 11),
                             sharex=False, sharey=True)
    for i, grp in enumerate([0, 1, 2]):
        mat = avgs[grp][list(CONSTRUCTS.keys())]
        vmin = float(mat.min().min())
        vmax = float(mat.max().max())
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=vmin, vmax=vmax, linewidths=0.5,
                    annot_kws={"size": 8}, cbar=True,
                    cbar_kws={"label": "Average Frequency"}, ax=axes[i])
        axes[i].set_title(f"Group {grp}", fontsize=13, fontweight="bold")
        axes[i].set_xlabel("Theoretical Construct", fontsize=11)
        if i == 0:
            axes[i].set_ylabel("Run", fontsize=11)
        axes[i].tick_params(axis="both", which="major", labelsize=9)
        plt.setp(axes[i].get_xticklabels(), rotation=45, ha="right")
        plt.setp(axes[i].get_yticklabels(), rotation=0)
    fig.suptitle("Average Frequency of Theoretical Constructs by Run and Group",
                 fontsize=14, fontweight="bold", y=0.975)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(os.path.join(PNG, "Rev_ConstructHeatmap_G012.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PLOT, "Rev_ConstructHeatmap_G012.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---- Figure 3: normalized heatmap (per 1,000 words) ----
    norm_avgs = {}
    for grp in [0, 1, 2]:
        nf = pd.read_csv(os.path.join(DATA, f"construct_keyword_g{grp}_runmean_normalized.csv"))
        norm_avgs[grp] = nf.set_index("Run")[list(CONSTRUCTS.keys())]
    fig3, axes3 = plt.subplots(1, 3, figsize=(14, 11), sharex=False, sharey=True)
    for i, grp in enumerate([0, 1, 2]):
        mat = norm_avgs[grp]
        vmin = float(mat.min().min()); vmax = float(mat.max().max())
        sns.heatmap(mat, annot=True, fmt=".2f", cmap="coolwarm",
                    vmin=vmin, vmax=vmax, linewidths=0.5,
                    annot_kws={"size": 8}, cbar=True,
                    cbar_kws={"label": "Frequency per 1,000 words"}, ax=axes3[i])
        axes3[i].set_title(f"Group {grp}", fontsize=13, fontweight="bold")
        axes3[i].set_xlabel("Theoretical Construct", fontsize=11)
        if i == 0:
            axes3[i].set_ylabel("Run", fontsize=11)
        axes3[i].tick_params(axis="both", which="major", labelsize=9)
        plt.setp(axes3[i].get_xticklabels(), rotation=45, ha="right")
        plt.setp(axes3[i].get_yticklabels(), rotation=0)
    fig3.suptitle("Average Construct Frequency per 1,000 Words by Run and Group",
                  fontsize=14, fontweight="bold", y=0.975)
    fig3.tight_layout(rect=[0, 0, 1, 0.93])
    fig3.savefig(os.path.join(PNG, "Rev_ConstructHeatmap_G012_normalized.png"), dpi=300, bbox_inches="tight")
    fig3.savefig(os.path.join(PLOT, "Rev_ConstructHeatmap_G012_normalized.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # ---- Figure 2: grouped bar chart, mean freq per construct by group + SEM ----
    summary = (long_all.groupby(["group", "construct"])["freq"]
               .agg(["mean", "sem", "count"]).reset_index())
    summary.to_csv(os.path.join(DATA, "construct_keyword_group_summary.csv"), index=False)
    norm_summary = (norm_long_all.groupby(["group", "construct"])["freq_per_1k_words"]
                    .agg(["mean", "sem", "count"]).reset_index())
    norm_summary.to_csv(os.path.join(DATA, "construct_keyword_group_summary_normalized.csv"), index=False)

    fig, ax = plt.subplots(figsize=(10, 6))
    constructs = list(CONSTRUCTS.keys())
    x = np.arange(len(constructs))
    width = 0.25
    for i, grp in enumerate([0, 1, 2]):
        sub = summary[summary["group"] == grp].set_index("construct").loc[constructs]
        ax.bar(x + i * width - width, sub["mean"], width, yerr=sub["sem"],
               capsize=3, label=f"Group {grp}")
    ax.set_xticks(x)
    ax.set_xticklabels(constructs, rotation=15, ha="right")
    ax.set_ylabel("Mean keyword frequency per dyad")
    ax.set_xlabel("Theoretical Construct")
    ax.set_title("Mean Raw Keyword Frequency per Dyad by Group")
    ax.legend(title="Group", frameon=True, fontsize=9, title_fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PNG, "Rev_ConstructBar_G012.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PLOT, "Rev_ConstructBar_G012.pdf"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print("Saved CSVs + PNG/PDF figures for G0, G1, G2 (raw + per-1k-words normalized).")
    print(summary.round(3).to_string())

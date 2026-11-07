"""Qualitative: rebuild construct heatmap with revised construct label.
Replaces 'common knowledge of operational vulnerability' / legacy 'Mutual Knowledge'
with 'salience of operational constraint'. Uses existing construct_frequency.csv if
present; otherwise emits a relabelled template + transcript excerpt helper.
"""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = "/Users/sonyalee/Documents/programming/sim"
DATA = os.path.join(BASE, "analysis/data")
PLOT = os.path.join(BASE, "analysis/plots")
PNG = os.path.join(BASE, "analysis/PNGplots")

OLD_LABELS = ["Mutual Knowledge", "common knowledge of operational vulnerability",
              "Common knowledge of operational vulnerability"]
NEW_LABEL = "Salience of operational constraint"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
})

src = os.path.join(DATA, "construct_frequency.csv")
if os.path.exists(src):
    df = pd.read_csv(src)
    renamed = {}
    for c in df.columns:
        if c in OLD_LABELS:
            renamed[c] = NEW_LABEL
    df = df.rename(columns=renamed)
    # if neither old label present but Mutual Knowledge exists, still map it
    df.to_csv(os.path.join(DATA, "construct_frequency_relabelled.csv"), index=False)
    # heatmap: mean construct frequency by cycle
    constructs = [c for c in [NEW_LABEL, "Loss Aversion", "Bounded Rationality", "Schelling Points"] if c in df.columns]
    if constructs and "cycle" in df.columns:
        piv = df.groupby("cycle")[constructs].mean()
        piv.index = ["Cycle " + str(i) for i in piv.index]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        sns.heatmap(piv, annot=True, fmt=".2f", cmap="Greens", linewidths=0.5, ax=ax,
                    cbar_kws={"label": "Mean frequency per negotiation"})
        ax.set_title("Qualitative constructs by cycle (salience of operational constraint)")
        ax.set_xlabel("Construct")
        ax.set_ylabel("Cycle")
        fig.tight_layout()
        fig.savefig(os.path.join(PLOT, "Rev_ConstructHeatmap.pdf"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(PNG, "Rev_ConstructHeatmap.png"), dpi=300, bbox_inches="tight")
        plt.close(fig)
        print("heatmap done, constructs:", constructs)
    else:
        print("columns:", df.columns.tolist())
else:
    print("no construct_frequency.csv found")

# transcript excerpt helper: pull 1 short excerpt per group from main-condition negotiations
import glob
neg_files = sorted(glob.glob(os.path.join(BASE, "data/rawNegotiations/*decay95_temp7_NEGOTIATIONS*.csv")))
print("negotiation files:", neg_files)
for f in neg_files:
    try:
        d = pd.read_csv(f)
        print(f.split("/")[-1], d.shape, d.columns.tolist())
        # save one excerpt (first deal-like negotiation, truncated) per file
        grp = d["group"].iloc[0] if "group" in d.columns else "?"
        sub = d.head(12).copy()
        sub.to_csv(os.path.join(DATA, f"revision_excerpt_grp{grp}.csv"), index=False)
    except Exception as e:
        print(f, "ERR", e)

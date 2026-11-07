"""Group-2-only construct heatmap, legacy by-cycle style, fixed layout.
Rows = runs 1..30 (plain numbers). No construct name in title.
Data: keyword-based construct coding on CURRENT grp2 transcripts
  data/rawNegotiations/temp/Qwen3-30B-A3B-Instruct-2507_decay95_temp7_NEGOTIATIONSgrp2.csv
(30 runs verified). Keyword lists mirror legacy CONSTRUCTS; 'Mutual Knowledge'
relabeled to 'Salience of operational constraint'. This gives a correctly-shaped
30-run matrix now; LLM recoding can drop-in replace the CSV later.
"""
import os, re
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

BASE = "/Users/sonyalee/Documents/programming/sim"
DATA = os.path.join(BASE, "analysis/data")
PLOT = os.path.join(BASE, "analysis/plots")
PNG = os.path.join(BASE, "analysis/PNGplots")

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 14, "axes.titleweight": "bold",
    "axes.labelsize": 12,
})

CONSTRUCTS = {
    # --- Step B tuned lists, grounded in corpus audit (counts over full G2 transcripts) ---
    # Salience of operational constraint: explicit shared-decay/cost talk
    # (margin-split math lives in Schelling; keep lists EXCLUSIVE so the
    # heatmap columns are comparable, not double-counted)
    'Salience of operational constraint': [
        'shared urgency',  # 1201
        'timely',  # 1083
        'symmetric',  # 1014
        'cost floor',  # 963
        'decay urgency',  # 822
        'efficient clearance',  # 518
        'prompt',  # 430
        'swift',  # 367
        'clear stock efficiently',  # 100
        'above cost',  # 1249 (corpus) -- supplier cost-floor talk
        'shared incentive', 'shared constraint', 'shared interest',
        'decay trajectory', 'decay rate', 'decay risk',
        'production cost',
        'accelerates clearance', 'avoid further decay', 'before further decay',
        'common ground', 'shared understanding', 'mutual awareness',
    ],
    # Loss Aversion: threshold/viability floor language (legacy generic phrases ~absent)
    'Loss Aversion': [
        'threshold',  # 770
        'sustainable',  # 957
        'viable',  # 358
        'minimum viable',  # 86
        'minimum sustainab',  # 46
        'ensure profitability',  # 147
        'healthy margin',  # 253
        'profitable margin',  # 112
        'justify the risk',  # 65
        'total loss',  # 104
        'spoilage',  # 1818 -- domain loss realisation; keep, drives level
        'waste',  # 81
        'below cost',
        'loss of efficiency', 'exposure to spoilage',
        'worst case', 'downside risk',
    ],
    # Bounded Rationality: compromise/fairness/efficiency heuristics
    'Bounded Rationality': [
        'reliable',  # 1407
        'balanced',  # 970
        'concession',  # 389
        'fair value',  # 188
        'fair compromise',  # 170
        'fairness',  # 121
        'reasonable compromise',  # 102
        'rational adjustment',  # 13
        'reasonable', 'acceptable', 'practical',
        'efficient', 'efficiency',
        'good faith', 'middle ground',
    ],
    # Schelling Points: focal anchors both sides compute from.
    # EXCLUSIVE home of margin-split math + shared anchors.
    'Schelling Points': [
        'midpoint',  # 2263
        'market value',  # 2779 -- shared anchor
        'profit margin',  # 404 -- focal split computation
        'mathematical midpoint',  # 90
        'half',
        '50%',
        'meet halfway', 'halfway', 'middle',
        'even split', 'split the difference',
        'standard', 'typical', 'usual', 'natural', 'obvious', 'focal',
    ],
}

SRC = os.path.join(BASE, "data/rawNegotiations/temp/Qwen3-30B-A3B-Instruct-2507_decay95_temp7_NEGOTIATIONSgrp2.csv")
df = pd.read_csv(SRC)
print("transcript rows:", df.shape, "runs:", sorted(df["run"].unique()))

# split into dyads per run: (run, supplier, retailer) -> concatenated messages
df["message"] = df["message"].fillna("").str.lower()
records = []
for (run, sup, ret), g in df.groupby(["run", "supplier", "retailer"]):
    text = " ".join(g["message"].tolist())
    freqs = {}
    for construct, keywords in CONSTRUCTS.items():
        freqs[construct] = sum(len(re.findall(re.escape(k), text)) for k in keywords)
    records.append({"run": run, **freqs})
dyad = pd.DataFrame(records)
print("dyads:", dyad.shape, "runs:", dyad["run"].nunique())
dyad.to_csv(os.path.join(DATA, "construct_keyword_g2_dyad.csv"), index=False)

# mean per negotiation, rows = runs 1..30 (plain numbers, file runs are 0..29)
avg = dyad.groupby("run")[list(CONSTRUCTS.keys())].mean()
avg.index = avg.index + 1  # display runs as 1..30
avg.index.name = "Run"
avg.to_csv(os.path.join(DATA, "construct_keyword_g2_runmean.csv"))

# single shared scale (legacy style); keyword lists are phrase-level now so
# column magnitudes are comparable. Tall figure, plain run numbers, neutral title.
fig, ax = plt.subplots(figsize=(12, 13))
sns.heatmap(avg, annot=True, fmt=".2f", cmap="coolwarm", center=0,
            linewidths=0.5, annot_kws={"size": 9},
            cbar_kws={"label": "Average Frequency"}, ax=ax)
ax.set_title("Average Frequency of Theoretical Constructs by Run (Group 2)", pad=20)
ax.set_xlabel("Theoretical Constructs")
ax.set_ylabel("Run")
ax.tick_params(axis="both", which="major", labelsize=10)
plt.setp(ax.get_xticklabels(), rotation=0, ha="center")
fig.tight_layout()
fig.savefig(os.path.join(PLOT, "Rev_ConstructHeatmap.pdf"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PNG, "Rev_ConstructHeatmap.png"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("heatmap done:", avg.shape)
print(avg.head().to_string())

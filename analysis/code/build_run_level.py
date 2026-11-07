"""Build run-level aggregates for revision analysis.
Main set: root CSVs (decay95/temp7/Qwen). Robustness: subfolders.
No legacy data used.
Outputs to analysis/data/revision_*.csv
"""
import os, glob
import pandas as pd
import numpy as np

BASE = "/Users/sonyalee/Documents/programming/sim"
FR = os.path.join(BASE, "data/finalResults")
SS = os.path.join(BASE, "data/simulationState")
OUT = os.path.join(BASE, "analysis/data")
os.makedirs(OUT, exist_ok=True)

N_POSSIBLE = 30
INIT_STOCK = 30000.0
MODEL_MAIN = "Qwen3-30B-A3B-Instruct-2507"

def load_deals(path):
    df = pd.read_csv(path)
    return df

def run_metrics_for_condition(deals_path, stock_path, condition, group):
    deals = pd.read_csv(deals_path)
    stock = pd.read_csv(stock_path)
    for c in ["final_price", "final_volume"]:
        if c in deals.columns:
            deals[c] = pd.to_numeric(deals[c], errors="coerce")
    # valid deals only
    valid = deals[(deals["status"] == "deal") & (deals["final_price"] > 0) & (deals["final_volume"] > 0)].copy()
    runs = sorted(set(deals["run"].unique().tolist()) | set(stock["run"].unique().tolist()))
    rows = []
    for r in runs:
        d = valid[valid["run"] == r]
        n_deals = len(d)
        vol = d["final_volume"].sum() if n_deals else 0.0
        vwap = (d["final_price"] * d["final_volume"]).sum() / vol if vol > 0 else np.nan
        completion = n_deals / N_POSSIBLE
        s = stock[stock["run"] == r]
        spoilage = s["decayed stock"].sum() if len(s) else np.nan
        sold = s["total sold"].sum() if len(s) else np.nan
        clearance = sold / INIT_STOCK if pd.notna(sold) else np.nan
        rows.append({"condition": condition, "group": group, "run": r,
                      "n_deals": n_deals, "vwap": vwap, "completion": completion,
                      "spoilage": spoilage, "clearance": clearance,
                      "total_vol": vol, "total_sold": sold})
    return pd.DataFrame(rows), valid

# ---- MAIN ----
main_groups = {}
main_valid = {}
for g in [0, 1, 2]:
    dp = os.path.join(FR, f"{MODEL_MAIN}_decay95_temp7_grp{g}.csv")
    sp = os.path.join(SS, f"{MODEL_MAIN}_decay95_temp7_STOCKgrp{g}.csv")
    df, valid = run_metrics_for_condition(dp, sp, "main_decay95_temp7_Qwen", g)
    main_groups[g] = df
    main_valid[g] = valid
run_main = pd.concat(main_groups.values(), ignore_index=True)
run_main.to_csv(os.path.join(OUT, "revision_run_level_main.csv"), index=False)

# cumulative agreements by round (main only)
cum_rows = []
for g in [0, 1, 2]:
    valid = main_valid[g]
    for r in sorted(valid["run"].unique().tolist()):
        d = valid[valid["run"] == r].sort_values("round")
        # rounds present in sim: 0..9
        for rr in range(10):
            c = (d["round"] <= rr).sum() / N_POSSIBLE
            cum_rows.append({"group": g, "run": r, "round": rr + 1, "cum_completion": c})
cum = pd.DataFrame(cum_rows)
cum.to_csv(os.path.join(OUT, "revision_cumulative_main.csv"), index=False)

# ---- ROBUSTNESS (g1 vs g2) ----
Q = MODEL_MAIN
robust_specs = [
    ("decay90", Q + "_decay90_temp7_grp{G}.csv", Q + "_decay90_temp7_STOCKgrp{G}.csv", "finalResults/decay", "simulationState/decay"),
    ("decay99", Q + "_decay99_temp7_grp{G}.csv", Q + "_decay99_temp7_STOCKgrp{G}.csv", "finalResults/decay", "simulationState/decay"),
    ("temp3", Q + "_decay95_temp3_grp{G}.csv", Q + "_decay95_temp3_STOCKgrp{G}.csv", "finalResults/temp", "simulationState/temp"),
    ("temp5", Q + "_decay95_temp5_grp{G}.csv", Q + "_decay95_temp5_STOCKgrp{G}.csv", "finalResults/temp", "simulationState/temp"),
    ("DeepSeek-V3", "DeepSeek-V3_decay95_temp7_grp{G}.csv", "DeepSeek-V3_decay95_temp7_STOCKgrp{G}.csv", "finalResults/model", "simulationState/model"),
    ("GLM-4-32B", "GLM-4-32B-0414_decay95_temp7_grp{G}.csv", "GLM-4-32B-0414_decay95_temp7_STOCKgrp{G}.csv", "finalResults/model", "simulationState/model"),
]
rob_frames = []
# include main as reference (g1,g2 subset)
mref = run_main[run_main["group"].isin([1, 2])].copy()
mref["condition"] = "main_decay95_temp7_Qwen"
rob_frames.append(mref)
for cond, dtmpl, stmpl, fdir, sdir in robust_specs:
    for g in [1, 2]:
        dp = os.path.join(BASE, "data", fdir, dtmpl.replace("{G}", str(g)))
        sp = os.path.join(BASE, "data", sdir, stmpl.replace("{G}", str(g)))
        if not (os.path.exists(dp) and os.path.exists(sp)):
            print("MISSING", dp, sp)
            continue
        df, _ = run_metrics_for_condition(dp, sp, cond, g)
        rob_frames.append(df)
run_rob = pd.concat(rob_frames, ignore_index=True)
run_rob.to_csv(os.path.join(OUT, "revision_run_level_robustness.csv"), index=False)

print("main:", run_main.shape, run_main.groupby("group").size().to_dict())
print("cum:", cum.shape)
print("robust:", run_rob.groupby(["condition", "group"]).size().to_dict())
print("dropped non-deal rows (main):", {g: (len(pd.read_csv(os.path.join(FR, f'{MODEL_MAIN}_decay95_temp7_grp{g}.csv'))) - len(main_valid[g])) for g in [0,1,2]})

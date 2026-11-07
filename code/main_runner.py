from simulation_core import *
import pandas as pd
import os


def next_run(*paths):
    """First free run number, continuing from the runs already in these files."""
    highest = -1
    for path in paths:
        if not os.path.exists(path):
            continue
        try:
            runs = pd.read_csv(path, usecols=["run"])["run"]
        except (ValueError, KeyError):
            continue
        if runs.notna().any():
            highest = max(highest, int(runs.max()))
    return highest + 1


# ── Parameter sweep ──────────────────────────────────────────────────────────
DECAY_RATES  = [0.95]
TEMPERATURES = [0.7]
MODELS = ["Qwen/Qwen3-30B-A3B-Instruct-2507"]
RUNS   = 7                 
GROUPS = [0]

# ─────────────────────────────────────────────────────────────────────────────

for model in MODELS:
    for decay_rate in DECAY_RATES:
        for temperature in TEMPERATURES:

            model_short = model.split("/")[-1]
            param_tag = f"{model_short}_decay{int(decay_rate*100)}_temp{int(temperature*10)}"

            for m in range(RUNS):
                for group in GROUPS:

                    filenameR = f"data/finalResults/{param_tag}_grp{group}.csv"
                    filenameS = f"data/simulationState/{param_tag}_STOCKgrp{group}.csv"
                    filenameP = f"data/simulationState/{param_tag}_PURCHASINGgrp{group}.csv"
                    filenameN = f"data/rawNegotiations/{param_tag}_NEGOTIATIONSgrp{group}.csv"

                    offerLog = []
                    negotiation_raw = []
                    stock = []
                    purchasing = []

                    suppliers = []
                    retailers = []
                    s1 = supplier("Supplier1", group, suppliers, decay_rate)
                    s2 = supplier("Supplier2", group, suppliers, decay_rate)
                    s3 = supplier("Supplier3", group, suppliers, decay_rate)

                    r1 = retailer("Retailer1", group, retailers, decay_rate)
                    r2 = retailer("Retailer2", group, retailers, decay_rate)
                    r3 = retailer("Retailer3", group, retailers, decay_rate)
                    r4 = retailer("Retailer4", group, retailers, decay_rate)
                    r5 = retailer("Retailer5", group, retailers, decay_rate)
                    r6 = retailer("Retailer6", group, retailers, decay_rate)
                    r7 = retailer("Retailer7", group, retailers, decay_rate)
                    r8 = retailer("Retailer8", group, retailers, decay_rate)
                    r9 = retailer("Retailer9", group, retailers, decay_rate)
                    r10 = retailer("Retailer10", group, retailers, decay_rate)

                    run = next_run(filenameR, filenameS, filenameP, filenameN) + m
                    print(f"Run {run} | {param_tag} | group {group}")

                    run_negotiations(
                        rounds, offerLog, negotiation_raw, stock, purchasing,
                        retailers, suppliers, decay_rate, temperature, model,
                        run=run
                    )

                    for path, rows in ((filenameR, offerLog), (filenameS, stock),
                                       (filenameN, negotiation_raw), (filenameP, purchasing)):
                        header = not os.path.exists(path)
                        pd.DataFrame(rows).to_csv(path, mode='a', header=header, index=False)

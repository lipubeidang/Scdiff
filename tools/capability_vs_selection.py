import sys, json, glob, os
import numpy as np

def parse(path):
    seed = None
    vc, tc = [], []
    for l in open(path, encoding="utf-8", errors="ignore").read().splitlines():
        if "in seed:" in l:
            try:
                seed = l.split("in seed:")[1].strip().split()[0]
            except Exception:
                pass
        if "vali_results" in l:
            d = json.loads(l.split("vali_results:")[1].strip().replace("'", '"'))
            vc.append((d["crps"], d["mse"]))
        elif "test_results" in l:
            d = json.loads(l.split("test_results:")[1].strip().replace("'", '"'))
            tc.append((d["crps"], d["mse"]))
    return seed, vc, tc

# group_label -> glob
groups = {
    "ETTh1_base": "results/runs/NsDiff_ETTh1_baseline/ETTh1/w168h1s192/*/output.log",
    "ETTh1_DP":   "results/runs/NsDiff_ETTh1_dp/ETTh1/w168h1s192/*/output.log",
    "ETTh2_base": "results/runs/NsDiff_ETTh2_base/ETTh2/w168h1s192/*/output.log",
    "ETTh2_DP":   "results/runs/NsDiff_ETTh2_dp/ETTh2/w168h1s192/*/output.log",
    "ETTm1_base": "results/runs/NsDiff_ETTm1_base/ETTm1/w168h1s192/*/output.log",
    "ETTm1_DP":   "results/runs/NsDiff_ETTm1_dp/ETTm1/w168h1s192/*/output.log",
    "Exch_base":  "results/runs/NsDiff_ExchangeRate_base/ExchangeRate/w168h1s192/*/output.log",
    "Exch_DP":    "results/runs/NsDiff_ExchangeRate_dp/ExchangeRate/w168h1s192/*/output.log",
}

def runs_for(pattern):
    out = {}
    for path in glob.glob(pattern):
        seed, vc, tc = parse(path)
        n = min(len(vc), len(tc))
        if n == 0:
            continue
        vcr = np.array([x[0] for x in vc[:n]])
        tms = np.array([x[1] for x in tc[:n]])
        tcr = np.array([x[0] for x in tc[:n]])
        bi = int(np.argmin(vcr))  # val-crps selection
        rec = dict(
            seed=seed, n=n,
            reported_mse=tms[bi], reported_crps=tcr[bi],   # what result.txt logs
            min_mse=tms.min(), mean_mse=float(tms.mean()),
            min_crps=tcr.min(), mean_crps=float(tcr.mean()),
            sel_ep=bi+1, best_ep=int(np.argmin(tms))+1,
        )
        # collapse duplicated-block logs (ETTh2) by seed: keep first
        out.setdefault(seed, rec)
    return out

print("%-10s %-9s | %-7s %-7s %-7s | %-7s %-7s | sel_ep best_ep" % (
    "group", "seed", "report", "MIN", "MEAN", "rep_crps", "min_crps"))
print("-"*92)
data = {}
for g, pat in groups.items():
    data[g] = runs_for(pat)
    for seed, r in sorted(data[g].items()):
        print("%-10s %-9s | %.3f   %.3f   %.3f   | %.4f  %.4f | %d      %d"
              % (g, seed, r["reported_mse"], r["min_mse"], r["mean_mse"],
                 r["reported_crps"], r["min_crps"], r["sel_ep"], r["best_ep"]))

print("\n=== paired base vs DP by seed (test_mse) ===")
print("%-7s %-9s | dReport  dMIN(capability)  dMEAN(capability)" % ("data", "seed"))
print("-"*70)
for ds in ["ETTh1", "ETTh2", "ETTm1", "Exch"]:
    b, d = data.get(ds+"_base", {}), data.get(ds+"_DP", {})
    for seed in sorted(set(b) & set(d)):
        rb, rd = b[seed], d[seed]
        print("%-7s %-9s | %+.3f   %+.3f            %+.3f"
              % (ds, seed, rd["reported_mse"]-rb["reported_mse"],
                 rd["min_mse"]-rb["min_mse"], rd["mean_mse"]-rb["mean_mse"]))

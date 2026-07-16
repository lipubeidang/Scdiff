import sys, json, glob, os
import numpy as np

def parse(path):
    vc, tc = [], []
    for l in open(path, encoding="utf-8", errors="ignore").read().splitlines():
        if "vali_results" in l:
            d = json.loads(l.split("vali_results:")[1].strip().replace("'", '"'))
            vc.append((d["crps"], d["mse"]))
        elif "test_results" in l:
            d = json.loads(l.split("test_results:")[1].strip().replace("'", '"'))
            tc.append((d["crps"], d["mse"]))
    return vc, tc

def dedupe(seq):
    if len(seq) < 4: return seq
    first = seq[0]
    for i in range(1, len(seq)):
        if seq[i] == first: return seq[:i]
    return seq

def slope(y):
    x = np.arange(len(y))
    if len(y) < 3: return 0.0
    return np.polyfit(x, y, 1)[0]

for pat in sys.argv[1:]:
    print("====", pat.split("/")[2], "====")
    agg = {"vmse":[], "tmse":[], "vcrps":[], "tcrps":[]}
    for path in sorted(glob.glob(pat)):
        vc, tc = parse(path)
        n = min(len(vc), len(tc)); vc, tc = vc[:n], tc[:n]
        cut = len(dedupe([x[0] for x in vc])); vc, tc = vc[:cut], tc[:cut]
        if len(vc) < 3: continue
        vmse = slope([x[1] for x in vc]); tmse = slope([x[1] for x in tc])
        vcrps = slope([x[0] for x in vc]); tcrps = slope([x[0] for x in tc])
        agg["vmse"].append(vmse); agg["tmse"].append(tmse)
        agg["vcrps"].append(vcrps); agg["tcrps"].append(tcrps)
    if agg["vmse"]:
        print("  per-epoch slope (mean over runs, + = worsening):")
        print("    val_mse  =%+.4f   test_mse =%+.4f" % (np.mean(agg["vmse"]), np.mean(agg["tmse"])))
        print("    val_crps =%+.4f   test_crps=%+.4f" % (np.mean(agg["vcrps"]), np.mean(agg["tcrps"])))

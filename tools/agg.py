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

# de-duplicate runs whose logs contain repeated epoch blocks: keep the first
# contiguous strictly-progressing block by trimming exact-repeat of epoch-1 stats.
def dedupe(seq):
    if len(seq) < 4:
        return seq
    first = seq[0]
    for i in range(1, len(seq)):
        if seq[i] == first:  # a later epoch repeats epoch-1 exactly -> block restart
            return seq[:i]
    return seq

print("%-12s %4s | %-26s | %-26s" % ("run", "n", "val-CRPS selected", "test_mse profile"))
for pat in sys.argv[1:]:
    print("==== glob:", pat, "====")
    sel, best, mean = [], [], []
    for path in sorted(glob.glob(pat)):
        vc, tc = parse(path)
        n = min(len(vc), len(tc))
        vc, tc = vc[:n], tc[:n]
        # dedupe by val_crps sequence repeat
        vcr_full = [x[0] for x in vc]
        cut = len(dedupe(vcr_full))
        vc, tc = vc[:cut], tc[:cut]
        n = cut
        if n == 0:
            continue
        vcr = np.array([x[0] for x in vc])
        tms = np.array([x[1] for x in tc])
        tcr = np.array([x[0] for x in tc])
        bi = int(np.argmin(vcr))
        sel_c = tcr[bi]; best_c = tcr.min(); mean_c = tcr.mean()
        sel.append(sel_c); best.append(best_c); mean.append(mean_c)
        tag = path.split(os.sep)[-2][:10]
        print("%-12s %4d | sel@ep%-2d test_crps=%.4f | best=%.4f@ep%d  mean=%.4f"
              % (tag, n, bi+1, sel_c, best_c, int(np.argmin(tcr))+1, mean_c))
    if sel:
        print("  GROUP test_CRPS  selected: mean=%.4f std=%.4f | best: mean=%.4f std=%.4f | mean-traj: mean=%.4f std=%.4f"
              % (np.mean(sel), np.std(sel), np.mean(best), np.std(best), np.mean(mean), np.std(mean)))

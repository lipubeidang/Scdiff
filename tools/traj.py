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

pattern = sys.argv[1]
for path in sorted(glob.glob(pattern)):
    vc, tc = parse(path)
    n = min(len(vc), len(tc))
    if n == 0:
        continue
    vc, tc = vc[:n], tc[:n]
    vcr = np.array([x[0] for x in vc]); tcr = np.array([x[0] for x in tc])
    vms = np.array([x[1] for x in vc]); tms = np.array([x[1] for x in tc])
    tag = path.split(os.sep)[-2][:10]
    print("===", tag, "epochs=", n, "===")
    for i in range(n):
        print("ep%2d val_crps=%.4f val_mse=%.3f | test_crps=%.4f test_mse=%.3f"
              % (i+1, vcr[i], vms[i], tcr[i], tms[i]))
    bi = int(np.argmin(vcr))
    print("  val-crps argmin=ep%d -> test_crps=%.4f test_mse=%.3f | best test_crps=%.4f@ep%d best test_mse=%.3f@ep%d"
          % (bi+1, tcr[bi], tms[bi], tcr.min(), int(np.argmin(tcr))+1, tms.min(), int(np.argmin(tms))+1))
    if n > 2:
        c_crps = np.corrcoef(vcr, tcr)[0, 1]
        c_mse = np.corrcoef(vms, tms)[0, 1]
        print("  corr(val_crps,test_crps)=%.2f  corr(val_mse,test_mse)=%.2f" % (c_crps, c_mse))

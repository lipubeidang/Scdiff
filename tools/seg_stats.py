import pandas as pd, numpy as np
for name, path in [("ETTh1", "data/ETTh1/ETTh1.csv"), ("ETTh2", "data/ETTh2/ETTh2.csv")]:
    df = pd.read_csv(path)
    cols = [c for c in df.columns if c != "date"]
    X = df[cols].values.astype(float)
    n = len(X)
    tr = (0, 12*30*24)
    va = (12*30*24, 12*30*24 + 4*30*24)
    te = (12*30*24 + 4*30*24, 12*30*24 + 8*30*24)
    mu = X[tr[0]:tr[1]].mean(0)
    sd = X[tr[0]:tr[1]].std(0) + 1e-8
    def Z(s):
        return (X[s[0]:s[1]] - mu) / sd
    Ztr, Zva, Zte = Z(tr), Z(va), Z(te)
    ot = cols.index("OT")
    print("====", name, "n=", n, "====")
    print("OT scaled  train m/s=%.3f/%.3f  val=%.3f/%.3f  test=%.3f/%.3f" % (
        Ztr[:, ot].mean(), Ztr[:, ot].std(), Zva[:, ot].mean(), Zva[:, ot].std(),
        Zte[:, ot].mean(), Zte[:, ot].std()))
    def vol(z):
        return np.std(np.diff(z[:, ot]))
    print("OT 1-step diff std  train=%.3f val=%.3f test=%.3f" % (vol(Ztr), vol(Zva), vol(Zte)))
    print("avg|mean shift| allfeat  val=%.3f test=%.3f" % (
        np.abs(Zva.mean(0)).mean(), np.abs(Zte.mean(0)).mean()))
    print("avg var allfeat  train=%.3f val=%.3f test=%.3f" % (
        Ztr.var(0).mean(), Zva.var(0).mean(), Zte.var(0).mean()))

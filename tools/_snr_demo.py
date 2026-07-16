import math
T=20
betas=[1e-4+(1e-2-1e-4)*i/(T-1) for i in range(T)]
alphas=[1-b for b in betas]
abar=[]; p=1.0
for a in alphas:
    p*=a; abar.append(p)
beta_bar=[1-x for x in abar]

def tilde(alpha):
    n=len(alpha); out=[0]*n
    for t in range(n):
        s=alpha[:t+1][::-1]; cp=1.0; acc=0.0
        for v in s:
            cp*=v; acc+=cp
        out[t]=acc
    return out
def hat(alpha):
    n=len(alpha); out=[0]*n
    for t in range(n):
        s=alpha[:t+1][::-1]; cp=1.0; acc=0.0
        for v in s:
            cp*=v; acc+=cp*v
        out[t]=acc
    return out
a_tilde=tilde(alphas); a_hat=hat(alphas)
beta_tilde=[a_tilde[i]-a_hat[i] for i in range(T)]

def snr(g,sy):
    out=[]
    for t in range(T):
        fn=(beta_bar[t]-beta_tilde[t])*g+beta_tilde[t]*sy
        out.append(abar[t]/fn)
    return out

print("step  abar     beta_bar  beta_tilde")
for t in range(T):
    print("%3d  %.4f  %.5f  %.5f"%(t,abar[t],beta_bar[t],beta_tilde[t]))

for (g,sy,name) in [(1.0,1.0,"g=sy=1 (degenerates to standard DDPM)"),(2.0,0.5,"g=2,sy=0.5 (prior var > true var)")]:
    s=snr(g,sy); log10=[math.log10(v) for v in s]
    print("\n== %s =="%name)
    print("logSNR(log10):", " ".join("%.2f"%v for v in log10))
    print("range %.2f .. %.2f  span=%.2f"%(max(log10),min(log10),max(log10)-min(log10)))
    mid=sum(1 for v in log10 if -1<=v<=1)
    print("steps with logSNR in [-1,1] (hard band):", mid, "/", T)

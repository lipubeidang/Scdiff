import math
T=20

# ---------- current linear schedule ----------
betas_lin=[1e-4+(1e-2-1e-4)*i/(T-1) for i in range(T)]
def abar_of(betas):
    out=[]; p=1.0
    for b in betas:
        p*=(1-b); out.append(p)
    return out
abar_lin=abar_of(betas_lin)

# ---------- redesigned: even in logSNR (reference g=sy, SNR=abar/(1-abar)) ----------
lam_max=2.0   # log10 SNR at clean end (t=0)
lam_min=-2.0  # log10 SNR at noisy end (t=T-1)
lam=[lam_max+(lam_min-lam_max)*k/(T-1) for k in range(T)]
abar_new=[1.0/(1.0+10**(-L)) for L in lam]      # target cumulative alpha per step
# back out betas from target abar (monotone decreasing abar)
betas_new=[]
prev=1.0
for k in range(T):
    alpha_k=abar_new[k]/prev
    betas_new.append(1-alpha_k)
    prev=abar_new[k]

def show(name,betas,abar):
    log10=[math.log10(abar[t]/(1-abar[t])) for t in range(T)]
    mid=sum(1 for v in log10 if -1<=v<=1)
    print("== %s =="%name)
    print(" beta range: %.5f .. %.5f"%(min(betas),max(betas)))
    print(" abar:    first=%.4f  last=%.4f  (last=signal kept at terminal)"%(abar[0],abar[-1]))
    print(" logSNR:  "+" ".join("%.2f"%v for v in log10))
    print(" hard band [-1,1]: %d/%d steps\n"%(mid,T))

show("CURRENT linear",betas_lin,abar_lin)
show("REDESIGN even-logSNR",betas_new,abar_new)
print("redesigned betas (paste into make_beta_schedule):")
print("["+", ".join("%.5f"%b for b in betas_new)+"]")

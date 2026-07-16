import math
T=20
betas=[1e-4+(1e-2-1e-4)*i/(T-1) for i in range(T)]
alphas=[1-b for b in betas]
abar=[]; p=1.0
for a in alphas:
    p*=a; abar.append(p)

# per-step amplification of the reverse posterior mean w.r.t. input y_t.
# With g=y_sigma the NsDiff posterior reduces to standard DDPM and one can show
#   S_t = d y_{t-1} / d y_t = 1/sqrt(alpha_t)
S=[1.0/math.sqrt(a) for a in alphas]
print("per-step amplification S_t = 1/sqrt(alpha_t):")
print(" min=%.5f  max=%.5f"%(min(S),max(S)))

# cumulative amplification of an error injected at the noisy start, by the time it
# reaches t=0 (product over the chain)
cum=1.0
for a in alphas[1:]:      # steps actually traversed
    cum*= 1.0/math.sqrt(a)
print("cumulative amplification over whole chain  = %.4f  (i.e. +%.1f%%)"%(cum,(cum-1)*100))

# noise magnitude actually injected per step (g=y_sigma=1 -> forward_noise = 1-abar)
print("\nforward_noise std sqrt(1-abar_t)  (how much eps perturbs the state):")
print(" t=0  %.4f   t=%d  %.4f"%(math.sqrt(1-abar[0]),T-1,math.sqrt(1-abar[T-1])))
# eps-error leak per step into y0_reparam ~ sqrt(noise)/sqrt(abar)
leak=[math.sqrt(1-abar[t])/math.sqrt(abar[t]) for t in range(T)]
print("eps-error leak factor sqrt(noise)/sqrt(abar): min=%.4f max=%.4f"%(min(leak),max(leak)))

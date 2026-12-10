import numpy as np, collections
from hz_common import windows, X
from rules import order
from pairs_common import identified_pairs
def sma(s,k):
    c=np.convolve(s,np.ones(k)/k,mode="same"); c[:k//2]=s[:k//2]; c[-(k//2):]=s[-(k//2):]; return c
def ema(s,a):
    out=np.empty_like(s); out[0]=s[0]
    for t in range(1,len(s)): out[t]=a*s[t]+(1-a)*out[t-1]
    return out
R=collections.defaultdict(lambda:collections.Counter())
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        D=[d for d in P if d["top"]==top]
        if not D: continue
        s=D[0]["body"]
        for nm,ser in (("raw",s),("sma3",sma(s,3)),("sma5",sma(s,5)),("ema.5",ema(s,0.5))):
            o=[order(ser,k,top) for k in range(200)]
            for K in (5,10,15,20,30):
                cand=[k for k in range(200) if min(o[k])>=K]
                # allow +-1 bar for smoothed series
                tol=0 if nm=="raw" else 1
                r=R[(nm,K)]; r["cands"]+=len(cand)
                for d in D:
                    r["n"]+=1; r["cov"]+=any(abs(c-d["i"])<=tol for c in cand)
for k,r in sorted(R.items()): print(f"  {k[0]:6s} K={k[1]:2d}  i coverage {r['cov']/r['n']:.3f}  candidates per side {r['cands']/(r['n']):.1f}")

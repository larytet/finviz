import numpy as np, collections
from hz_common import windows, X, pxw
from rules import nice_unit, half_grid_index, order
R=[]
for w in windows():
    has=any(p["kind"]==1 for p in w["patterns"])
    S1=[p["strength"] for p in w["patterns"] if p["kind"]==1]
    U=nice_unit(max(w["high"]),min(w["low"])); o,c=np.array(w["open"]),np.array(w["close"]); bt,bb=np.maximum(o,c),np.minimum(o,c)
    f={}
    for K in (5,10,15,25):
        cnt=collections.Counter()
        for k in range(200):
            if min(order(-bt,k,True))>=K: cnt[half_grid_index(bt[k],U)]+=1
            if min(order(bb,k,True))>=K: cnt[half_grid_index(bb[k],U)]+=1
        f[K]=max(cnt.values()) if cnt else 0
    h,l=np.array(w["high"]),np.array(w["low"])
    R.append((has,f[5],f[10],f[15],f[25],(w["patternsMaxRange"]-w["patternsMinRange"])/U,np.log(np.mean(h-l)/c[-1]),np.log(S1[0]) if S1 else np.nan))
A=np.array(R,float); has=A[:,0]==1
print("windows",len(A),"with kind1",has.sum())
for k,nm in enumerate(["max swings K5","K10","K15","K25","units","log ATR%"]):
    print(f"  {nm:14s} with {np.median(A[has,k+1]):.2f}  without {np.median(A[~has,k+1]):.2f}   AUC-ish {np.mean(A[has,k+1][:,None]>A[~has,k+1][None,:])+0.5*np.mean(A[has,k+1][:,None]==A[~has,k+1][None,:]):.3f}")
ok=has
for k,nm in enumerate(["K5","K10","K15","K25"]): print(f"  corr log S1 vs max swings {nm}: {np.corrcoef(A[ok,k+1],A[ok,7])[0,1]:+.3f}")

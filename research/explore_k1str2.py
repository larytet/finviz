import numpy as np
from hz_common import windows
from rules import nice_unit
R=[]
for w in windows():
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    c=np.array(w["close"]); h=np.array(w["high"]); l=np.array(w["low"]); v=np.array(w["volume"],float)
    U=nice_unit(h.max(),l.min()); M,m=w["patternsMaxRange"],w["patternsMinRange"]
    oth=[p["strength"] for p in w["patterns"] if p["kind"] in (2,3)]
    R.append((np.log(K1[0]["strength"]),np.log(c[-1]),np.log((h.max()-l.min())/c[-1]),np.log(np.mean(h-l)/c[-1]),np.log(v.mean()+1),(M-m)/U,np.log(np.mean(oth)) if oth else np.nan,K1[0]["y1"]/300,np.log(np.std(np.diff(np.log(c))))))
A=np.array(R); names=["log close","log range%","log ATR%","log vol","units","log mean line S","level y/300","log ret std"]
for k,n in enumerate(names):
    ok=~np.isnan(A[:,k+1]); print(f"  corr log S1 vs {n:16s} {np.corrcoef(A[ok,0],A[ok,k+1])[0,1]:+.3f}")

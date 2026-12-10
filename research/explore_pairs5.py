import collections, numpy as np
from hz_common import windows, X, pxw
from rules import order
from pairs_common import identified_pairs
C=collections.Counter(); n=0; Z=collections.defaultdict(list)
for w in windows():
    H,Lo,Cl=pxw(w["high"],w),pxw(w["low"],w),pxw(w["close"],w)
    for d in identified_pairs(w):
        n+=1; i,j,top,s=d["i"],d["j"],d["top"],d["body"]
        oi,oj=order(s,i,top),order(s,j,top)
        hl=H if top else Lo
        oih,ojh=order(hl,i,top),order(hl,j,top)
        C["i body order>=10"]+=min(oi)>=10; C["i hl order>=10"]+=min(oih)>=10; C["either"]+=min(oi)>=10 or min(oih)>=10
        C["j body swing>=3 (or edge)"]+=min(oj)>=3 or (j>=197 and oj[0]>=3); C["j hl swing>=3"]+=min(ojh)>=3 or (j>=197 and ojh[0]>=3)
        C["j recent60"]+=j>=140
        if min(oi)<10: Z["fail i: oi"].append(tuple(oi)); Z["fail i: oih"].append(tuple(oih))
        # percent move away from i before returning (zigzag-like) in price terms
        pr=w["patternsMaxRange"]-s*(w["patternsMaxRange"]-w["patternsMinRange"])/300
        k=j if j>i else 199
        seg=pr[i:j+1]; mv=(pr[i]-seg.min())/pr[i] if top else (seg.max()-pr[i])/pr[i]
        Z["retrace pct between i and j"].append(mv)
        if min(oi)<10: Z["retrace pct (oi<10)"].append(mv)
print(n)
for k,v in C.items(): print(f"  {k:28s} {v/n:.3f}")
for k,v in Z.items():
    if "pct" in k: print(k, np.percentile(v,[5,10,25,50]).round(3))
    else: print(k, collections.Counter(min(t) for t in v).most_common(12))

import numpy as np, collections
from hz_common import windows, X
from rules import pair_table
from pairs_common import identified_pairs
C=collections.Counter(); di=[]; dj=[]
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        T=[(d["i"],d["j"]) for d in P if d["top"]==top]
        if not T: continue
        tab=pair_table(w,2 if top else 3)
        keys={(d["i"],d["j"]):d for d in tab}
        if not any(t in keys for t in T): C["true not in set"]+=1; continue
        b=max(tab,key=lambda d:d["score"]); C["n"]+=1
        if (b["i"],b["j"]) in T: C["hit"]+=1; continue
        t=min(T,key=lambda t:abs(t[0]-b["i"])+abs(t[1]-b["j"]))
        tr=keys.get(t)
        if b["i"]==t[0]: C["same i, wrong j"]+=1; dj.append(b["j"]-t[1])
        elif b["j"]==t[1]: C["same j, wrong i"]+=1; di.append(b["i"]-t[0])
        else: C["both differ"]+=1
        if tr: C["score gap <0.5"]+= (b["score"]-tr["score"])<0.5
print(dict(C)); print("dj quantiles",np.percentile(dj,[10,25,50,75,90]) if dj else None); print("di quantiles",np.percentile(di,[10,25,50,75,90]) if di else None)
print("dj sign: pick later j", np.mean(np.array(dj)>0) if dj else None, " di sign: pick later i", np.mean(np.array(di)>0) if di else None)

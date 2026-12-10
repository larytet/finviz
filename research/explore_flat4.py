import numpy as np, collections
from hz_common import windows
from rules import nice_unit, X, order
C=collections.Counter(); diffs=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; h=U/2
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"]: continue
        top=p["kind"]==2; bp=np.maximum(o,c) if top else np.minimum(o,c); by=(M-bp)/pp
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); lvl=M-(p["y1"]+0.5)*pp
        if abs(lvl/h-round(lvl/h))*h/pp>=1: continue
        k=round(lvl/h); C["n"]+=1
        o_=[order(by,j,top) for j in range(200)]
        J=[j for j in range(max(i+5,140),200) if min(o_[j])>=3 or (j>=197 and o_[j][0]>=3)]
        C["round(i)"]+=round(bp[i]/h)==k
        C["some j: round(j)==k"]+=any(round(bp[j]/h)==k for j in J)
        C["some j: round(mean)==k"]+=any(round((bp[i]+bp[j])/2/h)==k for j in J)
        C["round(i)==k or (some j round(j)==k)"]+=round(bp[i]/h)==k or any(round(bp[j]/h)==k for j in J)
        C["some j: round(i)==k==round(j)"]+=any(round(bp[i]/h)==k==round(bp[j]/h) for j in J)
        C["floor/ceil(i)"]+=k in (np.floor(bp[i]/h),np.ceil(bp[i]/h))
        # level relative to anchor: outside (beyond extreme) or inside
        d=(bp[i]-lvl)/h*(1 if top else -1); diffs.append(d)
n=C["n"]; print({k:round(v/n,3) for k,v in C.items()},n)
d=np.array(diffs); print("anchor beyond level (anchor more extreme) share %.3f"%np.mean(d>0), np.round(np.percentile(d,[5,25,50,75,95]),2))

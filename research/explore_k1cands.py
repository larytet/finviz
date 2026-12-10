import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, order, half_grid_index, X
# Kind 1: profile of the true level vs other half-gridlines using prefix/suffix-extreme ideas and line-style anchors
C=collections.Counter(); R=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; h=U/2
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    ks=np.arange(math.ceil(m/h),math.floor(M/h)+1); ypx=np.floor((M-ks*h)/pp+1e-9)
    if k1[0]["y1"] not in ypx: continue
    C["n"]+=1; kt=ks[list(ypx).index(k1[0]["y1"])]
    # features per level: does the level separate? count bars above/below, crossings count, last close side, distance
    for k in ks:
        lv=k*h; above=(bb>lv).sum(); below=(bt<lv).sum(); cross=200-above-below
        R.append(dict(win=C['n'],y=k==kt, cross=cross, frac_above=above/200, dclose=abs(c[-1]-lv)/h, side=float(c[-1]>lv),
                      changes=int((np.diff(np.sign(c-lv))!=0).sum()), mid=abs(lv-(M+m)/2)/h, rank_from_close=0))
y=np.array([r["y"] for r in R]); print("levels",len(R),"true",y.sum())
for k in ("cross","frac_above","dclose","changes","mid"):
    v=np.array([r[k] for r in R],float); print(f"{k:12s} true median {np.median(v[y]):.2f}  others {np.median(v[~y]):.2f}")

import collections as _c
G=_c.defaultdict(list)
for r in R: G[r["win"]].append(r)
for key,sgn in (("changes",1),("cross",1),("dclose",-1),("mid",-1)):
    hit=sum(max(L,key=lambda r:(sgn*r[key],-r["dclose"]))["y"] for L in G.values()); print("top-1 by",key,"%.3f"%(hit/len(G)))
hit=sum(max(L,key=lambda r:(r["changes"]-0.5*r["dclose"]))["y"] for L in G.values()); print("changes - 0.5 dclose %.3f"%(hit/len(G)))

import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, order, half_grid_index
C=collections.Counter()
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    ytop=np.floor((M-bt)/pp); ybot=np.floor((M-bb)/pp); C["n"]+=1
    for K in (10,15,20):
        for mode in ("price","pixel"):
            D={}
            for j in range(200):
                for v,top,ser in ((bt[j],True,ytop),(bb[j],False,ybot)):
                    oo=order(-bt if top else bb,j,True) if mode=="price" else order(ser,j,top)
                    if min(oo)>=K: D.setdefault(half_grid_index(v,U),[]).append(j)
            if not D: continue
            k=max(D,key=lambda k:(len(D[k]),-abs(k*U/2-c[-1])))
            C[(mode,K)]+=math.floor((M-k*U/2)/pp+1e-9)==k1[0]["y1"]
print({k:(round(v/C["n"],3) if k!="n" else v) for k,v in C.items()})

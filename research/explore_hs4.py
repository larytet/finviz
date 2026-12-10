import numpy as np, collections
from hz_common import windows, X, pxw
from rules import order
def bar(x):
    m=np.flatnonzero(np.floor(X)==x); return int(m[0]) if len(m) else -1
W=list(windows()); res=collections.Counter(); fpos=collections.Counter()
for w in W:
    O,C=pxw(w["open"],w),pxw(w["close"],w)
    for kind,top in ((16,True),(17,False)):
        s=np.minimum(O,C) if top else np.maximum(O,C); v=-s if top else s; o=[order(s,k,top) for k in range(200)]
        rep=[p for p in w["patterns"] if p["kind"]==kind]
        act=(bar(rep[0]["x1"]),bar(rep[0]["x2"]),bar(rep[0]["x3"])) if rep else None
        for K in (8,10,15,20):
            for Kr in (5,9,15):
                piv=[k for k in range(200) if o[k][0]>=min(K,k) and o[k][1]>=min(K if k<190 else Kr,199-k) and k>0 and k<199]
                piv=[k for k in range(1,199) if o[k][0]>=K and (o[k][1]>=K or (k>=199-K and o[k][1]>=Kr and o[k][1]>=199-k))]
                trip=None
                for a,b,c in zip(piv,piv[1:],piv[2:]):
                    if v[b]>v[a] and v[b]>v[c]: trip=(a,b,c)
                if act: res[(K,Kr)]+= trip==act
                else: fpos[(K,Kr)]+= trip is not None
for k in sorted(res,key=lambda k:-res[k])[:8]: print(k,"match",res[k],"/18   triples found in windows without the pattern:",fpos[k])

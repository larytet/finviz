import numpy as np, collections
from hz_common import windows, X, pxw
from rules import order
rows=[]
for w in windows():
    O,C=pxw(w["open"],w),pxw(w["close"],w)
    for kind,top in ((16,True),(17,False)):
        s=np.minimum(O,C) if top else np.maximum(O,C); v=-s if top else s; o=[order(s,k,top) for k in range(200)]
        rep=bool([p for p in w["patterns"] if p["kind"]==kind])
        piv=[k for k in range(1,199) if o[k][0]>=20 and (o[k][1]>=20 or (k>=179 and o[k][1]>=5 and o[k][1]>=199-k))]
        trip=None
        for a,b,c in zip(piv,piv[1:],piv[2:]):
            if v[b]>v[a] and v[b]>v[c]: trip=(a,b,c)
        if not trip: continue
        a,b,c=trip; t1=v[a:b+1].min(); t2=v[b:c+1].min(); cl=(-C[-1] if top else C[-1])
        rows.append(dict(rep=rep,prom=v[b]-max(v[a],v[c]),sym=abs(v[a]-v[c]),dl=v[b]-v[a],dr=v[b]-v[c],neck=abs(t1-t2),depth=v[b]-max(t1,t2),
            sh_over_neck=min(v[a],v[c])-max(t1,t2), rec=199-c, width=c-a, bal=abs((b-a)-(c-b)), close_vs_neck=cl-min(t1,t2), close_vs_shoulder=cl-v[c], a=a,c=c))
P=[r for r in rows if r["rep"]]; N=[r for r in rows if not r["rep"]]
print("triples: reported",len(P),"not",len(N))
for k in ("prom","sym","dl","dr","neck","depth","sh_over_neck","rec","width","bal","close_vs_neck","close_vs_shoulder","a","c"):
    a=np.array([r[k] for r in P]); b=np.array([r[k] for r in N])
    print(f"  {k:18s} rep min/med/max {a.min():7.1f} {np.median(a):7.1f} {a.max():7.1f}   other p5/med/p95 {np.percentile(b,5):7.1f} {np.median(b):7.1f} {np.percentile(b,95):7.1f}")
import itertools
conds={"prom>=19":lambda r:r["prom"]>=19,"depth>=85":lambda r:r["depth"]>=85,"width>=84":lambda r:r["width"]>=84,"close<=shoulder-20":lambda r:r["close_vs_shoulder"]<=-20,
       "rec<=68":lambda r:r["rec"]<=68,"dl>=19":lambda r:r["dl"]>=19,"dr>=26":lambda r:r["dr"]>=26,"bal<=42":lambda r:r["bal"]<=42}
allc=list(conds)
tp=sum(all(conds[c](r) for c in allc) for r in P); fp=sum(all(conds[c](r) for c in allc) for r in N); print("all conditions: tp",tp,"/",len(P),"fp",fp)
for drop in allc:
    cs=[c for c in allc if c!=drop]; print(f"  without {drop:20s} tp {sum(all(conds[c](r) for c in cs) for r in P)} fp {sum(all(conds[c](r) for c in cs) for r in N)}")

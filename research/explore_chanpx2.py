import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw
C=collections.Counter()
def lines_for(body,i):
    js=np.arange(i+2,200); x0=np.floor(X[i]); y0=np.floor(body[i])
    return [(x0,y0,(np.floor(body[j])-y0)/(np.floor(X[j])-x0)) for j in js]
R={"floor":lambda v:np.floor(v+1e-9),"round":np.round,"ceil":lambda v:np.ceil(v-1e-9)}
def variants(L,avg):
    x0,y0,sl=L; y2=y0+sl*(600-x0); half=(600-x0)/2
    out={}
    for rn,rf in R.items():
        m=(y0+y2)/2; out["mid_"+rn]=(rf(m-avg*half),rf(m+avg*half))
        m2=(y0+np.floor(y2+1e-9))/2; out["midint_"+rn]=(rf(m2-avg*half),rf(m2+avg*half))
    return out
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}
    lines={(p["x1"],p["y1"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10): continue
        r=lines.get((q["x1"],q["y1"],q["y2"])); s=lines.get((q["x3"],q["y3"],q["y4"]))
        if not r or not s: continue
        C["pairs"]+=1
        ir=int(np.flatnonzero(np.floor(X)==r["x1"])[0]); is_=int(np.flatnonzero(np.floor(X)==s["x1"])[0])
        Br=np.minimum(P["open"],P["close"]); Bs=np.maximum(P["open"],P["close"])
        ok=collections.Counter()
        for a,b in itertools.product(lines_for(Br,ir),lines_for(Bs,is_)):
            if abs(a[2]-b[2])>=0.1: continue
            avg=(a[2]+b[2])/2; va=variants(a,avg); vb=variants(b,avg)
            for k in va:
                if va[k]==(r["y1"],r["y2"]) and vb[k]==(s["y1"],s["y2"]): ok[k]=1
        for k in ok: C[k]+=1
print(dict(C))

import numpy as np, collections
from hz_common import windows
from rules import X, pxw
C=collections.Counter(); n=0; miss=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        if any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(p["x1"],p["y1"]) or (q["x3"],q["y3"])==(p["x1"],p["y1"])) for q in w["patterns"]): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
        body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        if np.floor(body[i])!=p["y1"]: continue
        n+=1; js=np.arange(i+2,200); xi,xj=np.floor(X[i]),np.floor(X[js])
        def hits(series,off=0):
            yj=np.floor(series[js]); pred=p["y1"]+(yj-p["y1"])*(600-xi)/(xj-xi); return int((np.floor(pred+1e-9)==p["y2"]+off).sum())
        h=hits(body); C["any"]+=h>=1; C["unique"]+=h==1
        for off in (7,-7,15): C["chance_off%d"%off]+=hits(body,off)>=1
        if h==0:
            for k in ("open","close","high","low"): C["miss_"+k]+=hits(P[k])>=1
            C["miss"]+=1
print(n, dict(C))

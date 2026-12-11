import numpy as np, collections
from hz_common import windows
from rules import X, pxw
FX=np.floor(X); C=collections.Counter()
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10,11): continue
        for p in (key.get((q["x1"],q["y1"],q["x2"],q["y2"])), key.get((q["x3"],q["y3"],q["x4"],q["y4"]))):
            if not p: continue
            i=int(np.flatnonzero(FX==p["x1"])[0]); body=min(P["open"][i],P["close"][i]) if p["kind"]==2 else max(P["open"][i],P["close"][i])
            C["n"]+=1; d=p["y1"]-np.floor(body); C["y1 == floor body"]+=d==0; C["|d|<=1"]+=abs(d)<=1; C["|d|<=3"]+=abs(d)<=3
            C["flat" ]+= p["y1"]==p["y2"]
print(dict(C))

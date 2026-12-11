import numpy as np
from hz_common import windows
from rules import X, pxw
from pairs_common import identified_pairs_px
FX=np.floor(X); T=[]; S=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10): continue
        r=key.get((q["x1"],q["y1"],q["x2"],q["y2"])); s=key.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not r or not s: continue
        S.append(((r["y2"]-r["y1"])/(600-r["x1"]))-((s["y2"]-s["y1"])/(600-s["x1"])))
        # for each line: original through floor body at anchor i and body pixel point j; drawn passes (x1,y1+0.5)->(600,y2+0.5)
        for p,top in ((r,True),(s,False)):
            i=int(np.flatnonzero(FX==p["x1"])[0]); body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            yi=np.floor(body[i]); dslope=(p["y2"]-p["y1"])/(600-p["x1"])
            # original passes (FX[i], yi); drawn at x: p["y1"]+0.5+dslope*(x-FX[i]); find pivot fraction t where they meet, for each j
            # we don't know j: use offset at start: drawn_y1 - yi = -(a - dslope)*t*L  => need a. Report start offset in px instead
            T.append(p["y1"]+0.5-body[i])
T=np.array(T); S=np.array(S)
print("n lines",len(T),"drawn start minus anchor body px percentiles",np.round(np.percentile(T,[5,25,50,75,95]),2))
print("drawn slope difference r - s (kinds 9/10): percentiles",np.round(np.percentile(S,[5,25,50,75,95]),4))

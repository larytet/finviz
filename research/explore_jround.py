import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw
C=collections.Counter(); n=0
xr={"exact":lambda x:x,"floor":np.floor,"round":np.round}
yr={"exact":lambda y:y,"floor":np.floor,"round":np.round}
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        # skip channel members (rotated)
        if any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(p["x1"],p["y1"]) or (q["x3"],q["y3"])==(p["x1"],p["y1"])) for q in w["patterns"]): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        if abs(np.floor(body[i])-p["y1"])>0: C["anchor_not_body_floor"]+=1; continue
        n+=1; js=np.arange(i+2,200)
        for (xn,xf),(yn,yf) in itertools.product(xr.items(),yr.items()):
            xi,xj=xf(X[i]),xf(X[js]); yi,yj=yf(body[i]),yf(body[js])
            pred=yi+(yj-yi)*(600-xi)/(xj-xi)
            k=int((np.floor(pred+1e-9)==p["y2"]).sum())
            C[(xn,yn,"unique")]+=k==1; C[(xn,yn,"any")]+=k>=1
print("lines",n,C["anchor_not_body_floor"])
for k,v in sorted(C.items(),key=lambda kv:-kv[1] if isinstance(kv[0],tuple) else 0):
    if isinstance(k,tuple): print(k,v, "%.3f"%(v/n))

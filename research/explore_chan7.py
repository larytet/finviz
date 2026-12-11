import numpy as np, collections
from hz_common import windows
from rules import X, pxw
FX=np.floor(X); T=[]; E=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; key={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    for q in w["patterns"]:
        if q["kind"] not in (9,10): continue
        r=key.get((q["x1"],q["y1"],q["x2"],q["y2"])); s=key.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not r or not s: continue
        ir=int(np.flatnonzero(FX==r["x1"])[0]); is_=int(np.flatnonzero(FX==s["x1"])[0])
        br=np.minimum(P["open"],P["close"]); bs=np.maximum(P["open"],P["close"])
        mr=(r["y2"]-r["y1"])/(600-r["x1"]); ms=(s["y2"]-s["y1"])/(600-s["x1"])
        jr=np.arange(ir+2,200); js=np.arange(is_+2,200)
        ar=(np.floor(br[jr])-np.floor(br[ir]))/(FX[jr]-FX[ir]); as_=(np.floor(bs[js])-np.floor(bs[is_]))/(FX[js]-FX[is_])
        avg=(ar[:,None]+as_[None,:])/2
        # require avg close to both drawn slopes
        cost=np.abs(avg-mr)+np.abs(avg-ms)
        a,b=np.unravel_index(np.argmin(cost),cost.shape)
        E.append(cost[a,b])
        for (p,i,body,aa) in ((r,ir,br,ar[a]),(s,is_,bs,as_[b])):
            m=(mr+ms)/2; yi=np.floor(body[i])
            # drawn line: y = p.y1+0.5 + m (x - x1); original: y = yi + aa (x - FX[i]); intersection
            if abs(aa-m)<1e-3: continue
            xp=FX[i]+((p["y1"]+0.5)-yi)/(aa-m); T.append((xp-FX[i])/(600-FX[i]))
T=np.array(T); print("lines",len(T),"pivot fraction along x1..600: percentiles 10/25/50/75/90",np.round(np.percentile(T,[10,25,50,75,90]),3))
print("slope-match cost percentiles",np.round(np.percentile(E,[25,50,75,90]),4))

import numpy as np, itertools
from load import load_windows
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
items=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close","high","low")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if not (np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]): continue
        items.append((w,p,i,P))
for ser,mingap,excl in itertools.product(("body","close","open"),(1,3,5,10),(0,1,3,5)):
    errs=[]
    for w,p,i,P in items:
        top=p["kind"]==2
        s={"body":np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]),"close":P["close"],"open":P["open"]}[ser]
        y0=np.floor(P["open"][i]) if np.floor(P["open"][i])==p["y1"] else np.floor(P["close"][i])
        y0=P["open"][i] if np.floor(P["open"][i])==p["y1"] else P["close"][i]
        js=np.arange(i+mingap,200-excl)
        if len(js)==0: errs.append(99); continue
        sl=(s[js]-y0)/(X[js]-X[i])
        a=sl.min() if top else sl.max()     # resistance: line above all (pixel y smaller) -> min slope
        errs.append(abs(np.floor(y0+a*(600-X[i]))-p["y2"]))
    e=np.array(errs); print(f"{ser:5s} mingap={mingap:2d} excl_last={excl}: y2 exact {np.mean(e==0):.3f}  <=1 {np.mean(e<=1):.3f}  <=3 {np.mean(e<=3):.3f}")

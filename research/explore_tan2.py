import numpy as np, collections
from load import load_windows
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
C=collections.Counter(); pos=[]; depth=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if not (np.floor(P["open"][i])==p["y1"] or np.floor(P["close"][i])==p["y1"]): continue
        top=p["kind"]==2; s=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        y0=P["open"][i] if np.floor(P["open"][i])==p["y1"] else P["close"][i]
        # Finviz line slope interval from floor(y2): true y2 in [y2, y2+1)
        lo=(p["y2"]-y0)/(600-X[i]); hi=(p["y2"]+1-y0)/(600-X[i])
        js=np.arange(i+1,200); sl=(s[js]-y0)/(X[js]-X[i])
        # crossing bars: bars strictly beyond the line for every slope in the interval
        beyond = (sl < lo) if top else (sl > hi)
        nb=beyond.sum(); C[min(nb,8)]+=1
        if nb: pos.extend(((js[beyond]-i)/(199-i)).tolist()); depth.extend((np.abs(s[js[beyond]]-(y0+((lo+hi)/2)*(X[js[beyond]]-X[i])))).tolist())
print("# bodies beyond the line after anchor:", sorted(C.items()))
print("relative position of crossing bars (0=anchor,1=end) quantiles", np.percentile(pos,[10,25,50,75,90]).round(2))
print("crossing depth px quantiles", np.percentile(depth,[25,50,75,90]).round(1))

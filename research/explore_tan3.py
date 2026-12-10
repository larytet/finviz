import numpy as np, collections, itertools
from load import load_windows
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
items=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        src=[k for k in ("close","open") if np.floor(P[k][i])==p["y1"]]
        if src: items.append((p,i,P,src[0]))
print("anchor source:", collections.Counter(s for *_,s in items))
D=collections.Counter()
for p,i,P,src in items:
    top=p["kind"]==2; s=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
    y0=P[src][i]; lo=(p["y2"]-y0)/(600-X[i]); hi=(p["y2"]+1-y0)/(600-X[i])
    js=np.arange(i+1,200); sl=(s[js]-y0)/(X[js]-X[i]); beyond=(sl<lo) if top else (sl>hi)
    if beyond.sum()==1: D[(int(js[beyond][0]-i) if js[beyond][0]-i<=3 else ">3", src)]+=1
print("single crossing: offset from anchor, anchor source:", D.most_common())
for ser,excl in itertools.product(("close","open","same","body"),(0,3)):
    e=[]
    for p,i,P,src in items:
        top=p["kind"]==2
        s={"close":P["close"],"open":P["open"],"same":P[src],"body":np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])}[ser]
        y0=P[src][i]; js=np.arange(i+3,200-excl); sl=(s[js]-y0)/(X[js]-X[i]); a=sl.min() if top else sl.max()
        e.append(abs(np.floor(y0+a*(600-X[i]))-p["y2"]))
    e=np.array(e); print(f"tangent on {ser:5s} excl_last={excl}: y2 exact {np.mean(e==0):.3f} <=1 {np.mean(e<=1):.3f}")

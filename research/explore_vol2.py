import numpy as np, collections
from hz_common import windows, pxw, X
from rules import order
V=collections.defaultdict(list)
for w in windows():
    o,c,v=(np.array(w[k],float) for k in ("open","close","volume")); rv=v/np.median(v)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
        s=pxw(np.maximum(o,c) if top else np.minimum(o,c),w); ords=[min(order(s,j,top)) for j in range(200)]; oi=ords[i]
        others=[j for j in range(200) if j!=i and abs(ords[j]-oi)<=max(3,oi*0.3)]
        if len(others)>=10:
            pct=(np.sum(rv[others]<rv[i])+0.5*np.sum(rv[others]==rv[i]))/len(others)
            V["anchor"].append(pct); V["anchor rel vol"].append(rv[i]); V["others rel vol"].extend(rv[others].tolist())
a=np.array(V["anchor"]); print(f"anchor volume percentile among >=10 comparable swings: n={len(a)} mean {a.mean():.3f} (random 0.5), top 20% {np.mean(a>=0.8):.3f} (random 0.2), bottom 20% {np.mean(a<0.2):.3f}")
print(f"median relative volume: anchors {np.median(V['anchor rel vol']):.2f} vs comparable swings {np.median(V['others rel vol']):.2f}; share > 2x median volume: anchors {np.mean(np.array(V['anchor rel vol'])>2):.3f} vs {np.mean(np.array(V['others rel vol'])>2):.3f}")

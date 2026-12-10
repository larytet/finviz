import numpy as np, collections
from hz_common import windows, X, pxw
def st(v): return 2 if v>50 else 1 if v>10 else 0 if v>=-12 else -1 if v>=-50 else -2
M=[]; n=0
for w in windows():
    C=pxw(w["close"],w); O=pxw(w["open"],w); H=pxw(w["high"],w); L=pxw(w["low"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        n+=1; v=(C[-1]-p["y2"]) if p["kind"]==2 else (p["y2"]-C[-1])
        if st(v)!=p["status"]:
            vo=(O[-1]-p["y2"]) if p["kind"]==2 else (p["y2"]-O[-1])
            M.append((round(v,1),p["status"],st(v),p["kind"],p["y1"]==p["y2"],round(vo,1)))
print("lines",n,"misses",len(M))
print("distance v (ours) vs Finviz status:")
for m in sorted(M): print("  v %6.1f finviz %+d ours %+d kind %d flat %s  open-based v %6.1f"%m)

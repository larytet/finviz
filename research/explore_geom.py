"""Is each line exactly a 2-point line through bar prices? Use floor-interval of y1,y2 to find bars consistent with the true line."""
import numpy as np, collections
from load import load_windows
from feats import px, X
W = [w for w in load_windows() if w["patterns"]]
def consistent(w, p, dy2=0, series=("open","close","high","low")):
    P={k:px(w[k],w) for k in series}
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); x1=X[i]
    # true line y(x) = a + b*(x - x1) with a in [y1,y1+1), y(600) in [y2+dy2, y2+dy2+1)
    t=(X-x1)/(600-x1)
    lo = p["y1"]*(1-t) + (p["y2"]+dy2)*t; hi = lo + 1   # convex combination of intervals
    out=[]
    for k,v in P.items():
        for j in np.flatnonzero((v>=lo-1e-9)&(v<hi)&(np.arange(200)>i+1)): out.append((int(j),k))
    return i, out
for dy2 in (0, 3, -3):
    C=collections.Counter(); nsl=0
    for w in W:
        for p in w["patterns"]:
            if p["kind"] in (2,3) and p["y1"]!=p["y2"]:
                nsl+=1; i,out=consistent(w,p,dy2,("open","close"))
                C[min(len(out),4)]+=1
    print(f"dy2={dy2:+d}: sloped lines {nsl}; #consistent open/close bars after start: {sorted(C.items())}")

import numpy as np, collections
from load import load_windows
from feats import px, X
W = [w for w in load_windows() if w["patterns"]]
def cons_all(w,p,dy1=0,dy2=0,series=("open","close")):
    P={k:px(w[k],w) for k in series}; x1=X[int(np.flatnonzero(np.floor(X)==p["x1"])[0])]
    t=(X-x1)/(600-x1); lo=(p["y1"]+dy1)*(1-t)+(p["y2"]+dy2)*t
    # interval width: for t in [0,1] the union of [lo, lo+1)
    return sorted({int(j) for v in P.values() for j in np.flatnonzero((v>=lo-1e-9)&(v<lo+1))}), x1
for dd in ((0,0),(3,3),(-3,-3),(3,-3)):
    C=collections.Counter(); D=[]
    for w in W:
        o,c=px(w["open"],w),px(w["close"],w)
        for p in w["patterns"]:
            if p["kind"] in (2,3) and p["y1"]!=p["y2"]:
                i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
                if np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]: continue
                js,_=cons_all(w,p,*dd); js=[j for j in js if j>=i]
                C[min(len(js),4)]+=1
                if dd==(0,0) and len(js)>=1: D.append(js[0]-i)
    print(dd, "anchor-failing lines: #consistent bars", sorted(C.items()))
    if D: print("   first consistent bar minus start bar: quantiles", np.percentile(D,[10,25,50,75,90]))

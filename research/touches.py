import numpy as np
from feats import px, line_y, X
def touch_clusters(w, p, series="body", tol=8, gap=8):
    o,c,h,l = (px(w[k], w) for k in ("open","close","high","low"))
    res=p["kind"]==2; ly=line_y(p); i0=int(np.searchsorted(X,p["x1"]-1e-9))
    v={"body":np.minimum(o,c) if res else np.maximum(o,c),"close":c,"extreme":h if res else l}[series]
    g=(v-ly) if res else (ly-v)
    hit=[b for b in np.flatnonzero(np.abs(g)<=tol) if b>=i0]
    cl=[]; last=-999
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    reps=[min(cc,key=lambda b:abs(g[b])) for cc in cl]
    return reps, g, i0

import numpy as np
from load import load_windows
from feats import X, px
from explore_zig import order
from touches import touch_clusters
W = [w for w in load_windows() if w["patterns"]]
rows=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); src=[k for k in ("close","open") if np.floor(P[k][i])==p["y1"]]
        if not src: continue
        top=p["kind"]==2; s=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); y0=P[src[0]][i]
        js=np.arange(i+2,200); y2p=y0+(s[js]-y0)*(600-X[i])/(X[js]-X[i]); cj=js[np.floor(y2p)==p["y2"]]
        if len(cj)!=1: continue
        j=int(cj[0]); oi=order(s,i,top); oj=order(s,j,top)
        reps,g,i0=touch_clusters(w,p); L=600-p["x1"]
        rows.append((np.log(p["strength"]), p["bounces"], np.log(L), abs(p["y2"]-p["y1"])/L, np.log(1+oi[0]), np.log(1+oi[1]), np.log(1+oj[0]), np.log(X[j]-X[i]), np.log(1+min(oi)), len(reps)))
A=np.array(rows); y=A[:,0]
names=["bounces","lL","slope","log anchor left","log anchor right","log second left","log(xj-xi)","log anchor min order","my touches"]
for k,n in enumerate(names): print(f"  corr {n:22s} {np.corrcoef(A[:,k+1],y)[0,1]:+.3f}")
def fit(cols):
    F=np.c_[np.ones(len(y)),A[:,[c+1 for c in cols]]]; co=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@co; print(f"R2 {1-r.var()/y.var():.3f} {[names[c] for c in cols]} {np.round(co,3)}")
print("n", len(y)); fit([0,1]); fit([0,1,2]); fit([0,1,2,3,4,5]); fit([0,1,2,6]); fit([0,1,2,3,4,5,6])

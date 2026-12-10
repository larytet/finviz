import numpy as np
from load import load_windows
from touches import touch_clusters
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
rows=[]
for w in W:
    o,c=px(w["open"],w),px(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); anch=(np.floor(o[i])==p["y1"] or np.floor(c[i])==p["y1"]) and p["y1"]!=p["y2"]
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        t=X[np.array(reps)]; d=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; L=600-p["x1"]
        rows.append((np.log(p["strength"]), anch, len(reps), np.log(d).sum(), np.sum(np.log(np.array(segs)+1)), np.log(L), abs(p["y2"]-p["y1"])/L))
A=np.array(rows,float); y=A[:,0]; F=np.c_[np.ones(len(y)),A[:,2:]]
co=np.linalg.lstsq(F,y,rcond=None)[0]; r=y-F@co
for v in (1,0): m=A[:,1]==v; print("anchored" if v else "unanchored/horiz", m.sum(), "resid std", r[m].std().round(3))
m=A[:,1]==1; co2=np.linalg.lstsq(F[m],y[m],rcond=None)[0]; r2=y[m]-F[m]@co2; print("fit on anchored only R2", round(1-r2.var()/y[m].var(),3))

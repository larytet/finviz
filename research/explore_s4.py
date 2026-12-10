import numpy as np
from load import load_windows
from touches import touch_clusters
from feats import X
W = [w for w in load_windows() if w["patterns"]]
rows=[]; y=[]
for w in W:
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        t=X[np.array(reps)]; d=np.diff(t); n=len(t); L=600-p["x1"]
        rows.append(dict(n=n, lspan=np.log(t[-1]-t[0]+1), slogd=np.log(d+1).sum(), lL=np.log(L), lsumd2=np.log((d**2).sum()+1),
                         lprodd=np.log(np.prod(d)), lfirst=np.log(t[0]-p["x1"]+1), llast=np.log(600-t[-1]+1),
                         mres=np.abs(g[reps]).mean(), lmind=np.log(d.min()+1), lmeand=np.log(d.mean()), lsumd=np.log(d.sum()),
                         lpairs=np.log(sum(abs(a-b) for i,a in enumerate(t) for b in t[i+1:])), leucl=np.log(np.hypot(L,p["y2"]-p["y1"]))))
        y.append(np.log(p["strength"]))
y=np.array(y); names=list(rows[0]); F=np.array([[r[k] for k in names] for r in rows])
print("matched", len(y))
for n in names: print(f"  corr {n:8s} {np.corrcoef(F[:,names.index(n)],y)[0,1]:+.3f}")
def fit(cols):
    A=np.c_[np.ones(len(y)), F[:,[names.index(c) for c in cols]]]; co=np.linalg.lstsq(A,y,rcond=None)[0]; r=y-A@co
    print(f"R2 {1-r.var()/y.var():.3f}  {cols}  coef {np.round(co,3)}")
for cols in (["n"],["n","lL"],["n","lspan"],["n","slogd"],["n","lpairs"],["n","lspan","lL"],["n","slogd","lL"],["n","lspan","lL","mres"],["n","lpairs","lL","mres","lfirst","llast"],["slogd","lL","n","lfirst","llast","mres","lmind"]): fit(cols)

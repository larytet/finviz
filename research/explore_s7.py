import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from load import load_windows
from touches import touch_clusters
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
rows=[]; y=[]
for w in W:
    c=None
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]
        after=g[reps[-1]:].max(); before=g[i0:reps[0]+1].max() if reps[0]>i0 else 0
        n=len(reps); L=600-p["x1"]; t=X[np.array(reps)]; d=np.diff(t)
        f=dict(n=n, lL=np.log(L), slope=abs(p["y2"]-p["y1"])/L, lseg_sum=np.log(sum(segs)+1), lseg_prod=np.sum(np.log(np.array(segs)+1)),
               lafter=np.log(max(after,0)+1), lsegmax=np.log(max(segs)+1), lsegmin=np.log(min(segs)+1), slogd=np.log(d).sum(),
               lexc_x_d=np.sum(np.log(np.array(segs)+1)+np.log(d)), larea=np.log(np.clip(g[reps[0]:reps[-1]+1],0,None).sum()+1),
               larea_all=np.log(np.clip(g[i0:],0,None).sum()+1))
        rows.append(f); y.append(np.log(p["strength"]))
y=np.array(y); names=list(rows[0]); F=np.array([[r[k] for k in names] for r in rows])
for n in names: print(f"  corr {n:10s} {np.corrcoef(F[:,names.index(n)],y)[0,1]:+.3f}")
def fit(cols):
    A=np.c_[np.ones(len(y)), F[:,[names.index(c) for c in cols]]]; co=np.linalg.lstsq(A,y,rcond=None)[0]; r=y-A@co
    print(f"R2 {1-r.var()/y.var():.3f}  {cols}  coef {np.round(co,3)}")
for cols in (["n","lL"],["n","lseg_prod"],["n","lexc_x_d"],["n","lL","lseg_sum"],["n","slogd","lseg_prod","lL","slope"],["n","larea"],["n","larea","lL","slope"]): fit(cols)
pred=cross_val_predict(GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=0.05,random_state=0),F,y,cv=KFold(5,shuffle=True,random_state=0))
print(f"GBM CV R2 all: {1-((y-pred)**2).sum()/((y-y.mean())**2).sum():.3f}")

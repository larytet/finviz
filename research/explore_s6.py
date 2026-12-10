import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from load import load_windows
from touches import touch_clusters
from feats import X, features
W = [w for w in load_windows() if w["patterns"]]
R=[]
for w in W:
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        t=X[np.array(reps)]; d=np.diff(t); n=len(t); L=600-p["x1"]
        R.append((np.log(p["strength"]), n, np.log(L), p["x1"], np.log(d).sum(), np.log(t[-1]-t[0]), p["y1"]==p["y2"], abs(p["y2"]-p["y1"])/L, p["status"], np.abs(g[reps]).mean(), g[i0:].max(), np.clip(g[i0:],0,None).mean()))
A=np.array(R,float); y=A[:,0]
B=np.c_[np.ones(len(y)),A[:,1],A[:,2]]; r=y-B@np.linalg.lstsq(B,y,rcond=None)[0]
for lo,hi in ((0,30),(30,150),(150,300),(300,600)):
    m=(A[:,3]>=lo)&(A[:,3]<hi); print(f"x1 in [{lo},{hi}): n={m.sum()} resid std {r[m].std():.2f} mean {r[m].mean():+.2f}")
print("horizontal resid mean", r[A[:,6]==1].mean().round(2), "n", (A[:,6]==1).sum())
for name,col in (("abs slope",7),("status",8),("mres",9),("maxdev",10),("meandev",11)):
    print(f"corr resid vs {name}: {np.corrcoef(r,A[:,col])[0,1]:+.2f}")
for cols,label in (([1,2],"n,lL"),([1,4],"n,slogd"),([1,2,4,5,7,9,10,11],"many")):
    F=A[:,cols]; pred=cross_val_predict(GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=0.05,random_state=0),F,y,cv=KFold(5,shuffle=True,random_state=0))
    print(f"GBM CV R2 [{label}]: {1-((y-pred)**2).sum()/((y-y.mean())**2).sum():.3f}")
# interaction model
F=np.c_[np.ones(len(y)),A[:,1],A[:,2],A[:,1]*A[:,2],A[:,1]*A[:,5]]; rr=y-F@np.linalg.lstsq(F,y,rcond=None)[0]; print("interaction n*lL, n*lspan R2", round(1-rr.var()/y.var(),3))

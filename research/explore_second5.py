import numpy as np, math
from hz_common import windows
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
X_=[];y=[]
for w in windows():
    for kind in (2,3):
        f=sorted([p for p in w["patterns"] if p["kind"]==kind],key=lambda p:-p["strength"])
        if not f: continue
        a=f[0]; o=[p for p in w["patterns"] if p["kind"]==5-kind]
        k1=[p for p in w["patterns"] if p["kind"]==1]
        X_.append([math.log(a["strength"]),a["bounces"],a["status"],a["x1"],float(a["y1"]==a["y2"]),(a["y2"]-a["y1"])/(600-a["x1"]+1),a["y2"],
                   len(o),math.log(o[0]["strength"]) if o else 0,float(bool(k1)),k1[0]["y1"] if k1 else -1,float(kind==2)])
        y.append(len(f)==2)
X_=np.array(X_); y=np.array(y)
print("n",len(y),"two-line rate %.3f"%y.mean())
print("GBM CV acc with Finviz's own first-line features %.3f (base %.3f)"%(cross_val_score(GradientBoostingClassifier(max_depth=2,n_estimators=150),X_,y,cv=5).mean(),1-y.mean()))
for k,nm in enumerate(["logS","bounces","status","x1","flat","slope","y2","n_other","logS_other","k1","k1y","resist"]):
    print(f"{nm:10s} two {X_[y,k].mean():8.3f}  one {X_[~y,k].mean():8.3f}")
r=X_[:,11]==1
print("P(two | resistance) %.3f (n %d), P(two | support) %.3f (n %d)"%(y[r].mean(),r.sum(),y[~r].mean(),(~r).sum()))
for nm,cond in (("first line slope up (y2<y1)",X_[:,5]<0),("first line slope down",X_[:,5]>0),("flat",X_[:,4]==1)):
    for side,m in (("res",r),("sup",~r)):
        mm=cond&m; print(f"{nm:28s} {side}: P(two) {y[mm].mean():.3f} n {mm.sum()}")

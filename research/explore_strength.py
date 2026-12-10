import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, GroupKFold
from load import load_windows
from feats import features
W = [w for w in load_windows() if w["patterns"]]
rows=[]; y=[]; g=[]
for gi,w in enumerate(W):
    for p in w["patterns"]:
        if p["kind"] in (2,3):
            rows.append(features(w,p)); y.append(np.log(p["strength"])); g.append(gi)
names=list(rows[0]); Xf=np.array([[r[k] for k in names] for r in rows],float); y=np.array(y); g=np.array(g)
print("n", len(y), "log strength mean/std", y.mean().round(2), y.std().round(2), "strength min/med/max", np.exp(y.min()).round(1), np.exp(np.median(y)).round(1), np.exp(y.max()).round(1))
cs=[(np.corrcoef(Xf[:,i],y)[0,1],n) for i,n in enumerate(names) if Xf[:,i].std()>0]
for c,n in sorted(cs,key=lambda t:-abs(t[0]))[:15]: print(f"  corr {n:12s} {c:+.2f}")
# log-features correlations
for n in ("L","eucl","area_c","area_b","n_c3","n_b3","bounces","mean_c","absdy"):
    v=Xf[:,names.index(n)]; v=np.log(np.clip(v,1e-3,None)); print(f"  corr log({n}) {np.corrcoef(v,y)[0,1]:+.2f}")
pred=cross_val_predict(GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0),Xf,y,cv=GroupKFold(5),groups=g)
print("GBM grouped 5-fold R^2 of log strength:", round(1-((y-pred)**2).sum()/((y-y.mean())**2).sum(),3))
m=GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0).fit(Xf,y)
for imp,n in sorted(zip(m.feature_importances_,names),reverse=True)[:10]: print(f"  imp {n:12s} {imp:.3f}")

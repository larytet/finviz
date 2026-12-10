import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, GroupKFold
from load import load_windows
from feats import features, px, line_y, X
W = [w for w in load_windows() if w["patterns"]]
rows=[]; y=[]; g=[]
for gi,w in enumerate(W):
    v=np.asarray(w["volume"],float); c=px(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        f=features(w,p); ly=line_y(p); i0=int(np.searchsorted(X,p["x1"]-1e-9))
        near=np.abs(c-ly)<=4; near[:i0]=False
        f.update(lv_mean=np.log(v.mean()+1), lv_seg=np.log(v[i0:].mean()+1), lv_touch=np.log(v[near].sum()+1), lv_touchmean=np.log(v[near].mean()+1) if near.any() else 0,
                 lv_rel_touch=np.log((v[near].mean()+1)/(v.mean()+1)) if near.any() else 0, lv_last=np.log(v[-1]+1),
                 lprice=np.log(w["close"][-1]), ldrange=np.log(w["patternsMaxRange"]-w["patternsMinRange"]),
                 lrel_range=np.log((w["patternsMaxRange"]-w["patternsMinRange"])/w["close"][-1]),
                 lv_dollar=np.log(v.mean()*w["close"][-1]+1))
        rows.append(f); y.append(np.log(p["strength"])); g.append(gi)
names=list(rows[0]); Xf=np.array([[r[k] for k in names] for r in rows],float); y=np.array(y); g=np.array(g)
# partial correlation after removing bounces & log L
B=np.c_[np.ones(len(y)), Xf[:,names.index("bounces")], np.log(Xf[:,names.index("L")])]
res=y-B@np.linalg.lstsq(B,y,rcond=None)[0]
print("R2 of log s ~ bounces + log L:", round(1-res.var()/y.var(),3))
for n in names:
    xv=Xf[:,n==np.array(names)].ravel()
    if xv.std()>0: 
        r=xv-B@np.linalg.lstsq(B,xv,rcond=None)[0]
        if r.std()>0: print(f"  partial corr {n:14s} {np.corrcoef(r,res)[0,1]:+.2f}")
pred=cross_val_predict(GradientBoostingRegressor(n_estimators=500,max_depth=3,learning_rate=0.05,subsample=0.8,random_state=0),Xf,y,cv=GroupKFold(5),groups=g)
print("GBM grouped CV R^2:", round(1-((y-pred)**2).sum()/((y-y.mean())**2).sum(),3))

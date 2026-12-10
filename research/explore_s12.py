import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from load import load_windows
from touches import touch_clusters
from feats import X, px, line_y
W = [w for w in load_windows() if w["patterns"]]
rows=[]; y=[]
for w in W:
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; topx=lambda pr:(M-pr)*300/(M-m); toprice=lambda yy: M-yy*(M-m)/300
    o,c,h,l=(np.asarray(w[k],float) for k in ("open","close","high","low"))
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        top=p["kind"]==2; body=np.maximum(o,c) if top else np.minimum(o,c)
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        lp=toprice(line_y(p))   # line in price
        rel=(body-lp)/lp*(-1 if top else 1)   # >0 intact side, relative
        L=600-p["x1"]; t=X[np.array(reps)]; d=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]
        f=dict(n=len(reps), slogd=np.log(d).sum(), segp=np.sum(np.log(np.array(segs)+1)), lL=np.log(L), slope=abs(p["y2"]-p["y1"])/L,
               lrr=np.log((M-m)/c[-1]), lrr_hl=np.log((h.max()-l.min())/c[-1]), lvol=np.log(np.std(np.diff(np.log(c)))),
               lpx_per_pct=np.log(300/((M-m)/c[-1]*100)))
        for pct in (0.25,0.5,1,2,3):
            f[f"n_in_{pct}"]=np.sum(np.abs(rel[i0:])<=pct/100)
        # relative (percent) residual at touches and percent excursion
        f["seg_pct"]=np.sum(np.log(1+np.array([rel[a:b+1].max()*100 for a,b in zip(reps[:-1],reps[1:])]))) if len(reps)>1 else 0
        f["line_pct_change"]=np.log(abs(lp[-1]/lp[i0]-1)+1e-4)
        rows.append(f); y.append(np.log(p["strength"]))
y=np.array(y); names=list(rows[0]); F=np.array([[r[k] for k in names] for r in rows])
B=np.c_[np.ones(len(y)),F[:,[names.index(c) for c in ("n","slogd","segp","lL","slope")]]]; r=y-B@np.linalg.lstsq(B,y,rcond=None)[0]
for i,n in enumerate(names):
    v=F[:,i]-B@np.linalg.lstsq(B,F[:,i],rcond=None)[0]
    if v.std()>1e-9: print(f"  partial {n:16s} {np.corrcoef(v,r)[0,1]:+.3f}   raw corr {np.corrcoef(F[:,i],y)[0,1]:+.3f}")
pred=cross_val_predict(GradientBoostingRegressor(n_estimators=500,max_depth=3,learning_rate=0.05,random_state=0),F,y,cv=KFold(5,shuffle=True,random_state=0))
print(f"GBM CV R2 all: {1-((y-pred)**2).sum()/((y-y.mean())**2).sum():.3f}")

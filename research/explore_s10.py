import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from load import load_windows
from touches import touch_clusters
from feats import X, px, line_y
W = [w for w in load_windows() if w["patterns"]]
rows=[]; y=[]; base=[]
for w in W:
    P={k:px(w[k],w) for k in ("open","close","high","low")}
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        ly=line_y(p); L=600-p["x1"]; t=X[np.array(reps)]; d=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]
        f={}
        for sn,s in (("b",body),("c",P["close"]),("e",P["high"] if top else P["low"])):
            dd=np.abs(s-ly)
            for sig in (2,4,8):
                k=np.exp(-dd**2/(2*sig**2)); f[f"k{sn}{sig}_after"]=np.log(k[i0:].sum()+1e-3); f[f"k{sn}{sig}_before"]=np.log(k[:i0].sum()+1e-3)
        sg=(body-ly)*(1 if top else -1)
        f.update(cross_before=(sg[:i0]<-3).sum(), n=len(reps), slogd=np.log(d).sum(), segp=np.sum(np.log(np.array(segs)+1)), lL=np.log(L), slope=abs(p["y2"]-p["y1"])/L,
                 last_touch_age=600-t[-1], first_touch_off=t[0]-X[i0], meanres=np.abs(g[reps]).mean(), maxres=np.abs(g[reps]).max())
        rows.append(f); y.append(np.log(p["strength"]))
y=np.array(y); names=list(rows[0]); F=np.array([[r[k] for k in names] for r in rows])
B=np.c_[np.ones(len(y)),F[:,[names.index(c) for c in ("n","slogd","segp","lL","slope")]]]; r=y-B@np.linalg.lstsq(B,y,rcond=None)[0]
print("base R2", round(1-r.var()/y.var(),3))
pc=[]
for i,n in enumerate(names):
    v=F[:,i]; v=v-B@np.linalg.lstsq(B,v,rcond=None)[0]
    if v.std()>1e-9: pc.append((np.corrcoef(v,r)[0,1],n))
for c,n in sorted(pc,key=lambda t:-abs(t[0]))[:12]: print(f"  partial {n:16s} {c:+.3f}")
pred=cross_val_predict(GradientBoostingRegressor(n_estimators=500,max_depth=3,learning_rate=0.05,random_state=0),F,y,cv=KFold(5,shuffle=True,random_state=0))
print(f"GBM CV R2 all: {1-((y-pred)**2).sum()/((y-y.mean())**2).sum():.3f}")

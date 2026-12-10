import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from load import load_windows
from touches import touch_clusters
from feats import X, px
W = [w for w in load_windows() if w["patterns"]]
def order(s, j, top):   # bars to the left/right until a strictly more extreme value (pixel: top=min)
    n=len(s); L=R=0
    k=j-1
    while k>=0 and ((s[k]>=s[j]) if top else (s[k]<=s[j])): L+=1; k-=1
    k=j+1
    while k<n and ((s[k]>=s[j]) if top else (s[k]<=s[j])): R+=1; k+=1
    return L,R, k>=n, j-L-1<0
def amp(s,j,top,h=10):
    l=s[max(0,j-h):j+1]; r=s[j:j+h+1]
    f=(lambda v: v.max()-s[j]) if top else (lambda v: s[j]-v.min())
    return f(l), f(r)
rows=[]; y=[]
for w in W:
    o,c=px(w["open"],w),px(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        top=p["kind"]==2; body=np.minimum(o,c) if top else np.maximum(o,c)
        reps,g,i0=touch_clusters(w,p)
        if len(reps)!=p["bounces"]: continue
        ords=[order(body,j,top) for j in reps]; amps=[amp(body,j,top) for j in reps]; ampc=[amp(c,j,top,20) for j in reps]
        L=600-p["x1"]; t=X[np.array(reps)]; d=np.diff(t)
        f=dict(n=len(reps), slo_min=sum(np.log(1+min(a,b)) for a,b,_,_ in ords), slo_sum=sum(np.log(1+a+b) for a,b,_,_ in ords),
               slo_L=sum(np.log(1+a) for a,b,_,_ in ords), slo_R=sum(np.log(1+b) for a,b,_,_ in ords),
               sla=sum(np.log(1+a+b) for a,b in amps), sla_min=sum(np.log(1+min(a,b)) for a,b in amps), slac=sum(np.log(1+min(a,b)) for a,b in ampc),
               slogd=np.log(d).sum(), lL=np.log(L), slope=abs(p["y2"]-p["y1"])/L)
        rows.append(f); y.append(np.log(p["strength"]))
y=np.array(y); names=list(rows[0]); F=np.array([[r[k] for k in names] for r in rows])
for n in names: print(f"  corr {n:8s} {np.corrcoef(F[:,names.index(n)],y)[0,1]:+.3f}")
def fit(cols):
    A=np.c_[np.ones(len(y)), F[:,[names.index(c) for c in cols]]]; co=np.linalg.lstsq(A,y,rcond=None)[0]; r=y-A@co
    print(f"R2 {1-r.var()/y.var():.3f}  {cols}  coef {np.round(co,3)}")
for cols in (["slo_sum"],["slo_min"],["n","slo_sum"],["n","slo_min"],["n","sla"],["n","slac"],["n","slo_sum","slogd","lL","slope"],["n","slo_L","slo_R","sla","slogd","lL","slope"]): fit(cols)
pred=cross_val_predict(GradientBoostingRegressor(n_estimators=400,max_depth=3,learning_rate=0.05,random_state=0),F,y,cv=KFold(5,shuffle=True,random_state=0))
print(f"GBM CV R2: {1-((y-pred)**2).sum()/((y-y.mean())**2).sum():.3f}")

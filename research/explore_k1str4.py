import numpy as np, itertools
from hz_common import windows, X, pxw
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
rows=[]; ys=[]
def clusters(mask,gap):
    idx=np.flatnonzero(mask); cl=[]; last=-99
    for b in idx:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return cl
for w in windows():
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    y=K1[0]["y1"]+0.5; O,C,H,L=(pxw(w[k],w) for k in ("open","close","high","low")); top=np.minimum(O,C); bot=np.maximum(O,C)
    dist={"body":np.where((top<=y)&(bot>=y),0,np.minimum(np.abs(top-y),np.abs(bot-y))),
          "wick":np.where((H<=y)&(L>=y),0,np.minimum(np.abs(H-y),np.abs(L-y))),
          "close":np.abs(C-y)}
    f=[]
    for (nm,d),tol,gap in itertools.product(dist.items(),(2,4,8,15),(0,3,8)):
        cl=clusters(d<=tol,gap); n=len(cl)
        reps=[min(c,key=lambda b:d[b]) for c in cl]
        f+=[n, np.log(np.diff(X[reps])).sum() if n>=2 else 0, (reps[-1]-reps[0]) if n>=2 else 0]
    f+=[int(((top<=y)&(bot>=y)).sum()), abs(C[-1]-y), y]
    rows.append(f); ys.append(np.log(K1[0]["strength"]))
A=np.array(rows,float); yv=np.array(ys)
print("n",len(yv),"features",A.shape[1])
print("GBM CV R2", cross_val_score(HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05),A,yv,cv=5,scoring="r2").mean().round(3))
# linear with best few
best=[]
f=np.arange(len(yv))%5
def cv(cols):
    Z=np.c_[np.ones(len(yv)),A[:,cols]]; pr=np.zeros_like(yv)
    for k in range(5):
        tr=f!=k; b=np.linalg.lstsq(Z[tr],yv[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@b
    return 1-np.mean((yv-pr)**2)/np.var(yv)
sel=[]
for step in range(5):
    c=max((cv(sel+[k]),k) for k in range(A.shape[1]) if k not in sel); sel.append(c[1]); print("  forward step",step,"R2",round(c[0],3),"feature",c[1])

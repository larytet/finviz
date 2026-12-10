import numpy as np, collections
from hz_common import windows, X, pxw
from rules import order
rows=[]; ys=[]; grp=[]
for wi,w in enumerate(windows()):
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    p=K1[0]; y=p["y1"]+0.5
    O,C,H,L=(pxw(w[k],w) for k in ("open","close","high","low")); top=np.minimum(O,C); bot=np.maximum(O,C)
    ot=[order(top,k,True) for k in range(200)]; ob=[order(bot,k,False) for k in range(200)]
    f=[1]
    for K in (3,5,10,15,25):
        for tol in (4,8,15):
            f.append(np.log1p(sum(1 for k in range(200) if (min(ot[k])>=K and abs(top[k]-y)<=tol) or (min(ob[k])>=K and abs(bot[k]-y)<=tol))))
    near=(np.abs(top-y)<=8)|(np.abs(bot-y)<=8); idx=np.flatnonzero(near); cl=1+int((np.diff(idx)>8).sum()) if len(idx) else 0
    f+= [cl, np.log1p(np.sum((top<=y)&(bot>=y))), np.log1p(abs(C[-1]-y)), np.log1p(near.sum()), abs(y-150)/100]
    rows.append(f); ys.append(np.log(p["strength"])); grp.append(wi)
A=np.array(rows); y=np.array(ys)
print("n",len(y)," log strength std",y.std().round(3))
def cv(cols):
    Z=A[:,cols]; f=np.arange(len(y))%5; pr=np.zeros_like(y)
    for k in range(5):
        tr=f!=k; b=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@b
    return 1-np.mean((y-pr)**2)/np.var(y)
print("all features CV R2", round(cv(list(range(A.shape[1]))),3))
best=[]
for c in range(1,A.shape[1]): best.append((cv([0,c]),c))
print("best single:", sorted(best,reverse=True)[:5])
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score
print("GBM CV R2", cross_val_score(HistGradientBoostingRegressor(max_iter=200),A,y,cv=5,scoring="r2").mean().round(3))

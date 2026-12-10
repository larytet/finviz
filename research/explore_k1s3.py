import numpy as np, math
import hz_common
from hz_common import windows
from rules import X, gaps_for, pxw
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import HistGradientBoostingRegressor
def build(sets):
    hz_common.SETS=sets; R=[]; Y=[]
    for w in windows():
        k1=[p for p in w["patterns"] if p["kind"]==1]
        if not k1: continue
        P={k:pxw(w[k],w) for k in ("open","close","high","low")}; v=np.abs(np.diff(P["close"])).mean()
        y=k1[0]["y1"]+0.5; top=np.minimum(P["open"],P["close"]); bot=np.maximum(P["open"],P["close"])
        f=[]
        for tol in (5,10):
            # touches from above (support-like: body bottom near level) and below (resistance-like: body top near level)
            gs=y-bot; gr=top-y   # >0 when body is above level (support side) / below level (resistance side)
            rs=gaps_for(gs,0,tol=tol,gap=3); rr=gaps_for(gr,0,tol=tol,gap=3)
            allr=sorted(set(rs)|set(rr))
            f+= [len(rs),len(rr),len(allr)]
            if len(allr)>=2:
                d=np.diff(X[np.array(allr)]); f+=[np.log(d).sum(), np.log(d).mean()]
            else: f+=[0,0]
        cross=int(((top<y-3)&(bot>y+3)).sum())   # bodies straddling the level
        above=float((bot<y).mean())
        V=np.array(w['volume'],float); C=np.array(w['close'],float)
        f+=[math.log1p(cross),above,math.log(v),abs(P["close"][-1]-y)/v,math.log1p(abs(P["close"][-1]-y)),y, math.log(V.mean()+1), math.log((V*C).mean()+1), math.log(C[-1])]
        R.append(f); Y.append(math.log(k1[0]["strength"]))
    return np.array(R),np.array(Y)
A,ya=build(["1","2","3"]); B,yb=build(["5"])
m=LinearRegression().fit(A,ya); print(f"kind 1 strength linear: train {m.score(A,ya):.3f} fresh {m.score(B,yb):.3f}  n {len(ya)}/{len(yb)}, log S std {ya.std():.2f}")
g=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15).fit(A,ya); print(f"kind 1 strength GBM: fresh {g.score(B,yb):.3f}")

from scipy.stats import spearmanr
for k,nm in ((-3,"log mean volume"),(-2,"log dollar volume"),(-1,"log price")):
    print(nm,"spearman with log S (sets 1-3): %.3f"%spearmanr(A[:,k],ya).correlation)

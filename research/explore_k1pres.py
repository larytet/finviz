import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, order, half_grid_index
rows=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    has=any(p["kind"]==1 for p in w["patterns"])
    f={}
    for K in (5,10,15,20):
        D=collections.Counter()
        for j in range(200):
            for v,s in ((bt[j],-bt),(bb[j],bb)):
                if min(order(s,j,True))>=K: D[half_grid_index(v,U)]+=1
        f["max%d"%K]=max(D.values()) if D else 0
    f["span_units"]=(M-m)/U; f["vol"]=np.std(np.diff(np.log(c))); f["trend"]=abs(c[-1]-c[0])/(M-m)
    f["n_lines"]=sum(p["kind"] in (2,3) for p in w["patterns"]); f["flat_lines"]=sum(p["kind"] in (2,3) and p["y1"]==p["y2"] for p in w["patterns"])
    rows.append((has,f))
y=np.array([r[0] for r in rows]); print("windows",len(y),"with kind 1 %.3f"%y.mean())
for k in rows[0][1]:
    v=np.array([r[1][k] for r in rows],float)
    print(f"{k:12s} with {np.mean(v[y]):.2f}  without {np.mean(v[~y]):.2f}")
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_score
Xm=np.array([[r[1][k] for k in rows[0][1]] for r in rows])
print("GBM CV acc %.3f base %.3f"%(cross_val_score(GradientBoostingClassifier(max_depth=2),Xm,y,cv=5).mean(),max(y.mean(),1-y.mean())))

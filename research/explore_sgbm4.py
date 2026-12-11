import math, numpy as np
import hz_common
from hz_common import windows
from rules import X, gaps_for, original_lines, line_from, order
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
def build(sets):
    hz_common.SETS=sets; F=[]; y=[]
    for w in windows():
        Ol=original_lines(w)
        P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
        for q in w["patterns"]:
            if q["kind"] not in (2,3): continue
            top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
            ly=line_from(Ol[id(q)]); g=sg*(b-ly); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
            if len(reps)<2: continue
            d=np.diff(X[np.array(reps)]); e=[max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]
            oi=order(b,i,top)
            prof=[np.min(g[k:k+10]) if k<200 else 0 for k in range(0,200,10)]
            f=[len(reps),np.log(d).sum(),np.log1p(e).sum(),math.log(600-X[i]),abs(Ol[id(q)][2]),np.log1p(oi[0]),np.log1p(oi[1]),
               np.log1p(int((g[i:]<-3).sum())),np.sum(np.abs(g[reps])),sg*(P["close"][-1]-ly[-1]),float(q["y1"]==q["y2"]),float(top),
               max(d),min(d),max(e) if e else 0,i]+prof
            F.append(f); y.append(math.log(q["strength"]))
    return np.array(F),np.array(y)
A,ya=build(["1","2","3"]); B,yb=build(["4"])
lin=LinearRegression().fit(A[:,:5],ya); print("linear 5 terms: set4 R2 %.3f"%lin.score(B[:,:5],yb))
lin2=LinearRegression().fit(A,ya); print("linear all: set4 R2 %.3f"%lin2.score(B,yb))
g=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.04,max_leaf_nodes=15).fit(A,ya); print("GBM all: set4 R2 %.3f"%g.score(B,yb))
from sklearn.inspection import permutation_importance
names=["n","sumlogd","sumlog1pe","logL","slope","log_oil","log_oir","log_cross","sum|g|","closegap","flat","top","maxd","mind","maxe","i"]+["prof%d"%k for k in range(20)]
r=permutation_importance(g,B,yb,n_repeats=5,random_state=0)
for k in np.argsort(-r.importances_mean)[:14]: print(f"{names[k]:10s} {r.importances_mean[k]:.3f}")
for keep in ([0,1,2,3,4],[0,1,2,3,4,12,13,14],[0,1,2,3,4,7,8,9],[0,1,2,3,4,12,13,14,7,8,9,5]):
    gg=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.04,max_leaf_nodes=15).fit(A[:,keep],ya); print([names[k] for k in keep],"GBM set4 %.3f"%gg.score(B[:,keep],yb))

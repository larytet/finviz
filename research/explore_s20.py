import numpy as np, math
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score, GroupKFold
F=[]; y=[]; G=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,b=O[id(p)]; ly=y0+b*(X-x0); g=sg*(body-ly)[i:]
        prof=np.interp(np.linspace(0,len(g)-1,40),np.arange(len(g)),g)
        mins=[g[int(a):int(c)+1].min() for a,c in zip(np.linspace(0,len(g)-1,11)[:-1],np.linspace(0,len(g)-1,11)[1:])]
        F.append(np.r_[np.log1p(np.maximum(prof,0)),mins,math.log(600-X[i]),abs(b),p["bounces"],len(g)]); y.append(math.log(p["strength"])); G.append(wi)
F=np.array(F); y=np.array(y); G=np.array(G)
cv=GroupKFold(5)
print("n",len(y)," GBM on raw profile + L, slope, Finviz bounces:", cross_val_score(HistGradientBoostingRegressor(max_iter=400,learning_rate=0.04),F,y,cv=cv,groups=G,scoring="r2").mean().round(3))

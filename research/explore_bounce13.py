import numpy as np, itertools
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score
exec(open("explore_bounce1.py").read().split("res=[]")[0])
F=[]; y=[]
for d in D:
    g=d["g"]; f=[]
    for tol,gap,skip in itertools.product((4,6,8,10,12),(3,8),(0,3,6,10)):
        f.append(count(g[:len(g)-skip] if skip else g,tol,gap))
    f+=[len(g), np.abs(g).min()]
    F.append(f); y.append(min(d["b"],7))
F=np.array(F); y=np.array(y)
print("best single variant:", max(np.mean(F[:,k]==y) for k in range(F.shape[1]-2)).round(3))
print("GBM over 40 counting variants, 5-fold CV exact:", cross_val_score(HistGradientBoostingClassifier(max_iter=200),F,y,cv=5,scoring="accuracy").mean().round(3))

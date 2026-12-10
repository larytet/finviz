import numpy as np, math
from hz_common import windows, X, pxw
from rules import original_lines, line_from, gaps_for
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import cross_val_score, GroupKFold
rows=[]; ys=[]; grp=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc,H,L,C=pxw(w["open"],w),pxw(w["close"],w),pxw(w["high"],w),pxw(w["low"],w),pxw(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["bounces"]!=2: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); ly=line_from(O[id(p)]); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=2: continue
        a,b=reps; Lx=600-X[i]; e=g[a:b+1].max(); ea=g[b:].max() if b<199 else 0; sl=(ly[-1]-ly[i])/Lx
        f=[np.log(X[b]-X[a]),np.log1p(max(e,0)),np.log(Lx),abs(sl),sl,np.log1p(max(ea,0)),199-b,a-i,abs(g[a]),abs(g[b]),sg*(C[-1]-ly[-1]),
           np.log1p(int((g[i:]<-3).sum())),np.log1p(np.abs(g[i:]).mean()),p["kind"],float(p["y1"]==p["y2"]),ly[-1]/300,np.log1p(np.abs(g[b:]).mean())]
        wk=sg*((H if top else L)-ly)
        for tol in (2,5,10):
            f+= [np.log1p(int((np.abs(wk[i:])<=tol).sum())), np.log1p(int((wk[i:]<-tol).sum()))]
        f+=[np.log1p(np.abs(wk[i:]).mean()), np.log1p(max(-wk[i:].min(),0)), np.log1p(int((np.abs(g[i:])<=2).sum())), np.log1p(int((np.abs(g[i:])<=5).sum()))]
        rows.append(f); ys.append(math.log(p["strength"])); grp.append(wi)
A=np.array(rows); y=np.array(ys); G=np.array(grp)
print("2-bounce lines",len(y),"log S std",y.std().round(3))
cv=GroupKFold(5)
def lin(cols):
    pr=np.zeros_like(y)
    for tr,te in cv.split(A,y,G):
        Z=np.c_[np.ones(len(y)),A[:,cols]]; bb=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[te]=Z[te]@bb
    return 1-np.mean((y-pr)**2)/np.var(y)
print("linear log d, log(1+e), log L, |slope|:",round(lin([0,1,2,3]),3)," all linear:",round(lin(list(range(A.shape[1]))),3))
print("GBM all:", cross_val_score(HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05),A,y,cv=cv,groups=G,scoring="r2").mean().round(3))
print("linear base + wick features:",round(lin([0,1,2,3]+list(range(17,A.shape[1]))),3))

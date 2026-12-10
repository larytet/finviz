import numpy as np, math
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
rows=[]; ys=[]; grp=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); pp=(w["patternsMaxRange"]-w["patternsMinRange"])/300
    h,l,c=np.array(w["high"]),np.array(w["low"]),np.array(w["close"]); atr=np.mean(h-l); price=c[-1]
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,b=O[id(p)]; ly=y0+b*(X-x0); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=p["bounces"] or len(reps)<2: continue
        t=X[np.array(reps)]; e=np.array([max(g[a:cc+1].max(),0) for a,cc in zip(reps[:-1],reps[1:])]); Lx=600-X[i]
        e_pct=e*pp/price*100; e_atr=e*pp/atr; sl=abs(ly[-1]-ly[i])/Lx
        rows.append([1,len(reps),np.log(np.diff(t)).sum(),np.log1p(e).sum(),np.log(Lx),sl, np.log1p(e_pct).sum(), np.log1p(e_atr).sum(), np.log(e+1e-3).sum(), np.log1p(e/10).sum(), sl*pp/price*600*100])
        ys.append(math.log(p["strength"])); grp.append(wi)
A=np.array(rows); y=np.array(ys); G=np.array(grp)
def cvr2(cols):
    Z=A[:,cols]; u=np.unique(G); rng=np.random.default_rng(1); fm=dict(zip(u,rng.integers(0,5,len(u)))); fo=np.array([fm[x] for x in G]); pr=np.zeros_like(y)
    for k in range(5):
        tr=fo!=k; bb=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@bb
    return 1-np.mean((y-pr)**2)/np.var(y)
print("px excursion (base)", round(cvr2([0,1,2,3,4,5]),4))
print("% excursion", round(cvr2([0,1,2,6,4,5]),4)); print("ATR excursion", round(cvr2([0,1,2,7,4,5]),4)); print("log e", round(cvr2([0,1,2,8,4,5]),4)); print("log1p(e/10)", round(cvr2([0,1,2,9,4,5]),4))
print("slope in % per canvas", round(cvr2([0,1,2,3,4,10]),4)); print("px + % excursion", round(cvr2([0,1,2,3,4,5,6]),4))

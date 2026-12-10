import numpy as np, math, collections
from hz_common import windows, X, pxw
from rules import original_lines, line_from, gaps_for
rows=[]; ys=[]; grp=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc,H,L=pxw(w["open"],w),pxw(w["close"],w),pxw(w["high"],w),pxw(w["low"],w); V=np.array(w["volume"],float)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); ly=line_from(O[id(p)]); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=p["bounces"] or len(reps)<2: continue
        t=X[np.array(reps)]; dd=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
        base=[1,len(reps),np.log(dd).sum(),np.sum(np.log(np.maximum(segs,0)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx]
        cg=sg*(Pc[199]-ly[199])
        extra=[np.log1p(abs(cg)), cg/100, np.log1p(199-reps[-1]), np.log1p(abs(g[199])), np.log1p(H[199]-L[199] if False else L[199]-H[199]),
               np.log1p(abs(g[reps[-1]])), np.log1p(max(np.max(g[reps[-1]:]),0)) , np.log(V[199]/np.median(V)) , np.log1p(np.abs(g[np.array(reps)]).sum())]
        rows.append(base+extra); ys.append(math.log(p["strength"])); grp.append(wi)
A=np.array(rows); y=np.array(ys); grp=np.array(grp)
names=["log|close gap|","close gap/100","log bars since last touch","log|g199|","log range199","log|g last touch|","log max excursion after last touch","log rel vol199","log sum touch dist"]
def cvr2(cols):
    Z=A[:,cols]; u=np.unique(grp); rng=np.random.default_rng(1); f=rng.integers(0,5,len(u)); fm=dict(zip(u,f)); fo=np.array([fm[g] for g in grp]); pr=np.zeros_like(y)
    for k in range(5):
        tr=fo!=k; b=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@b
    return 1-np.mean((y-pr)**2)/np.var(y)
base=list(range(6)); print("n",len(y)," base CV R2",round(cvr2(base),4))
for k,nm in enumerate(names): print(f"  + {nm:38s} {cvr2(base+[6+k]):.4f}")
print("  + all", round(cvr2(list(range(A.shape[1]))),4))

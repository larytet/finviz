import numpy as np, math
from hz_common import windows, X, pxw
from rules import original_lines, line_from, gaps_for
rows=[]; ys=[]; grp=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc,H,L=pxw(w["open"],w),pxw(w["close"],w),pxw(w["high"],w),pxw(w["low"],w)
    bodypx=np.median(np.abs(Po-Pc))+0.1; rngpx=np.median(L-H)+0.1
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2; sg=1 if top else -1
        body=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); ly=line_from(O[id(p)]); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=p["bounces"] or len(reps)<2: continue
        t=X[np.array(reps)]; dd=np.diff(t); segs=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
        base=[1,len(reps),np.log(dd).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx]
        res=np.abs(g[np.array(reps)])
        extra=[np.log(res+0.5).sum(), np.log(res+0.5).mean(), np.log(bodypx), np.log(rngpx), len(reps)*np.log(rngpx), np.sum(np.log(np.array(segs)+1)-np.log(rngpx)), np.log(dd).sum()-0*1]
        rows.append(base+extra); ys.append(math.log(p["strength"])); grp.append(wi)
A=np.array(rows); y=np.array(ys); grp=np.array(grp)
def cvr2(cols):
    Z=A[:,cols]; u=np.unique(grp); rng=np.random.default_rng(1); fm=dict(zip(u,rng.integers(0,5,len(u)))); fo=np.array([fm[g] for g in grp]); pr=np.zeros_like(y)
    for k in range(5):
        tr=fo!=k; b=np.linalg.lstsq(Z[tr],y[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@b
    return 1-np.mean((y-pr)**2)/np.var(y)
base=list(range(6)); print("n",len(y),"base",round(cvr2(base),4))
for k,nm in enumerate(["sum log resid","mean log resid","log median body px","log median range px","n*log range px","sum log(1+exc) - log range px"]):
    print(f"  + {nm:34s} {cvr2(base+[6+k]):.4f}")
print("  + resid + range", round(cvr2(base+[6,9]),4), " + resid+range+n*range", round(cvr2(base+[6,9,10]),4))
Z=A[:,base+[6,9,10]]; b=np.linalg.lstsq(Z,y,rcond=None)[0]; print("coef",b.round(3))
tick=[]; rp=[]
for wi,w in enumerate(windows()):
    h,l,c=np.array(w["high"]),np.array(w["low"]),np.array(w["close"]); tick.append(w.get("ticker","?")); rp.append(np.log((h.max()-l.min())/c[-1]))
rp=np.array(rp); T=np.array(tick)
Z=A[:,base]; b=np.linalg.lstsq(Z,y,rcond=None)[0]; r=y-Z@b
x=rp[grp]; print("corr residual vs log range%:",np.corrcoef(r,x)[0,1].round(3))
for q in (0.004,0.01,0.03,0.1,0.3,1):
    m=np.exp(x)<=q; print(f"  range% <= {q}: n {m.sum()} mean resid {r[m].mean() if m.any() else 0:+.2f}")
A2=np.c_[A,x,np.maximum(x-np.log(0.05),0)*0+np.minimum(x-np.log(0.05),0)]; A=A2
print("+ log range%", round(cvr2(base+[A.shape[1]-2]),4), " + hinge below 5%", round(cvr2(base+[A.shape[1]-1]),4), "both", round(cvr2(base+[A.shape[1]-2,A.shape[1]-1]),4))

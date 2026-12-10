import numpy as np, math
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
rows=[]; ys=[]; grp=[]; meta=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,b=O[id(p)]; ly=y0+b*(X-x0); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=p["bounces"] or len(reps)<2: continue
        t=X[np.array(reps)]; segs=[max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
        base=[1,len(reps),np.log(np.diff(t)).sum(),np.sum(np.log(np.array(segs)+1)),np.log(Lx),abs(ly[-1]-ly[i])/Lx]
        ex=[]
        for back in (10,25,50,100):
            seg=g[max(0,i-back):i]; avail=len(seg)
            ex+=[np.log1p(int((np.abs(seg)<=8).sum())), np.log1p(int((seg<-8).sum())), np.log1p(int((seg<=8).sum())), avail]
        rows.append(base+ex); ys.append(math.log(p["strength"])); grp.append(wi); meta.append(i)
A=np.array(rows); y=np.array(ys); G=np.array(grp); I=np.array(meta)
def cvr2(cols,mask=None):
    m=np.ones(len(y),bool) if mask is None else mask
    Z=A[m][:,cols]; yy=y[m]; gg=G[m]; u=np.unique(gg); rng=np.random.default_rng(1); fm=dict(zip(u,rng.integers(0,5,len(u)))); fo=np.array([fm[x] for x in gg]); pr=np.zeros_like(yy)
    for k in range(5):
        tr=fo!=k; bb=np.linalg.lstsq(Z[tr],yy[tr],rcond=None)[0]; pr[~tr]=Z[~tr]@bb
    return 1-np.mean((yy-pr)**2)/np.var(yy)
base=list(range(6)); print("n",len(y),"base",round(cvr2(base),4))
names=[]
for back in (10,25,50,100): names+=[f"pre{back} touch",f"pre{back} cross",f"pre{back} touch|cross",f"pre{back} avail"]
for k,nm in enumerate(names):
    if "avail" in nm: continue
    print(f"  + {nm:20s} {cvr2(base+[6+k]):.4f}")
m=I>=50; print("lines with >= 50 bars before start:",m.sum(),"base",round(cvr2(base,m),4),"+pre50 touch|cross",round(cvr2(base+[6+10],m),4), "+ pre50 touch, cross", round(cvr2(base+[6+8,6+9],m),4))

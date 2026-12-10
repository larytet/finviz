import numpy as np, math, collections
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
R=collections.defaultdict(list); K1=collections.defaultdict(list)
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w); d=w["date"][-1]
    for p in w["patterns"]:
        if p["kind"]==1: K1[d].append(math.log(p["strength"]))
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,b=O[id(p)]; ly=y0+b*(X-x0); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=p["bounces"] or len(reps)<2: continue
        t=X[np.array(reps)]; e=[max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]; Lx=600-X[i]
        R[d].append(math.log(p["strength"])-CP@np.r_[1,len(reps),np.log(np.diff(t)).sum(),np.log1p(e).sum(),np.log(Lx),abs(ly[-1]-ly[i])/Lx])
for d in sorted(R): print(d, "lines n",len(R[d]),"mean resid %.3f sd %.3f"%(np.mean(R[d]),np.std(R[d])), "| kind1 n",len(K1[d]),"mean log S %.3f"%np.mean(K1[d]) if K1[d] else "")

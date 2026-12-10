import math, numpy as np, sys
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import X, gaps_for, pair_table
from pairs_common import identified_pairs_px
c=fp.STRENGTH_COEF
def predS(g,i,ly):
    reps=gaps_for(g,i,tol=9)
    if len(reps)<2: return None
    d=np.diff(X[np.array(reps)]); e=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]
    return c[0]+c[1]*len(reps)+c[2]*np.log(d).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(600-X[i])+c[5]*abs(ly[-1]-ly[i])/(600-X[i])
rows=[]
for w in windows():
    for d in identified_pairs_px(w):
        p=d["p"]
        if max(q["strength"] for q in w["patterns"] if q["kind"]==p["kind"])!=p["strength"]: continue
        s=d["body"]; top=d["top"]; sg=1 if top else -1
        T=pair_table(w,p["kind"]); P=[]
        for t in T:
            a=(s[t["j"]]-s[t["i"]])/(X[t["j"]]-X[t["i"]]); ly=s[t["i"]]+a*(X-X[t["i"]]); v=predS(sg*(s-ly),t["i"],ly)
            if v is not None: P.append((v,t["i"],t["j"]))
        mine=[v for v,i,j in P if i==d["i"] and j==d["j"]]
        if not mine or len(P)<3: continue
        rank=sum(v>mine[0] for v,_,_ in P)
        rows.append((rank, math.log(p["strength"])-mine[0], len(P)))
R=np.array(rows,float); print("n",len(R))
for lo,hi in ((0,0),(1,2),(3,9),(10,1e9)):
    m=(R[:,0]>=lo)&(R[:,0]<=hi); print(f"pred-strength rank {lo}-{hi}: n {m.sum()}, mean residual {R[m,1].mean():+.3f}")
print("argmax predicted strength = Finviz strongest: %.3f"%np.mean(R[:,0]==0))

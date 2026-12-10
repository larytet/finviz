import numpy as np, math
from scipy.optimize import least_squares
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
D=[]; G=[]
for wi,w in enumerate(windows()):
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,b=O[id(p)]; ly=y0+b*(X-x0); g=sg*(body-ly); reps=gaps_for(g,i)
        if len(reps)!=p["bounces"] or len(reps)<2: continue
        d=np.diff(X[np.array(reps)]); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])]); Lx=600-X[i]
        D.append((d,e,Lx,abs(ly[-1]-ly[i])/Lx,len(reps),math.log(p["strength"]))); G.append(wi)
G=np.array(G); y=np.array([t[5] for t in D])
def model_base(th,t): d,e,L,s,n,_=t; return th[0]+th[1]*n+th[2]*np.log(d).sum()+th[3]*np.log1p(e).sum()+th[4]*math.log(L)+th[5]*s
def model_sum(th,t):
    d,e,L,s,n,_=t; return th[0]+np.log(np.sum(np.exp(th[1]*np.log(d)+th[2]*np.log1p(e)))+1e-12)+th[3]*math.log(L)+th[4]*s+th[5]*n
def model_sumprod(th,t):
    d,e,L,s,n,_=t; seg=th[1]*np.log(d)+th[2]*np.log1p(e); return th[0]+np.sum(seg)+th[3]*np.log(np.sum(d*(1+e))) + th[4]*math.log(L)+th[5]*s+th[6]*n
def cv(model,k):
    u=np.unique(G); rng=np.random.default_rng(1); fm=dict(zip(u,rng.integers(0,5,len(u)))); fo=np.array([fm[x] for x in G]); pr=np.zeros_like(y)
    for f in range(5):
        tr=np.flatnonzero(fo!=f); te=np.flatnonzero(fo==f)
        r=least_squares(lambda th:np.array([model(th,D[q]) for q in tr])-y[tr], np.r_[5,np.zeros(k-1)]+0.1, max_nfev=3000)
        pr[te]=[model(r.x,D[q]) for q in te]
    return 1-np.mean((y-pr)**2)/np.var(y)
print("n",len(y)); print("base",round(cv(model_base,6),4)); print("sum of segments",round(cv(model_sum,6),4)); print("prod + log sum",round(cv(model_sumprod,7),4))

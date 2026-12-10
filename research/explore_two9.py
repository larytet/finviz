import numpy as np, collections
from hz_common import windows, X
from rules import order, pxw, same
def setup(w,kind):
    o,c=pxw(w["open"],w),pxw(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c)
    return s,top,1 if top else -1,[order(s,k,top) for k in range(200)]
def ok(s,sg,i,j,tol=5,mx=2):
    a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly); return int((g[i+1:j]<-tol).sum())<=mx, ly
def first_i(s,sg,o,j,minA=10):
    for i in range(0,j-4):
        if min(o[i])>=minA and ok(s,sg,i,j)[0]: return i
def last_i(s,sg,o,j,minA=10,excl=None):
    for i in range(j-5,-1,-1):
        if i!=excl and min(o[i])>=minA and ok(s,sg,i,j)[0]: return i
def L_(s,sg,i,j):
    ly=ok(s,sg,i,j)[1]; return (int(np.floor(X[i])),ly[-1])
C=collections.Counter()
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        s,top,sg,o=setup(w,kind)
        J=[k for k in range(199,-1,-1) if o[k][0]>=15 and o[k][1]>=8]
        if not J: continue
        j=J[0]; iA=first_i(s,sg,o,j)
        if iA is None: continue
        A=L_(s,sg,iA,j); n=len(Lk); C[f"n{n}"]+=1
        hitA=[p for p in Lk if same(A[0],A[1],p)]
        C[f"A hits, shown={n}"]+=bool(hitA)
        other=[p for p in Lk if not same(A[0],A[1],p)]
        # chain candidate: j'=iA, i' = first_i for j'
        iC=first_i(s,sg,o,iA) if iA>5 else None
        cand={"chain(first i to iA)":None if iC is None else (iC,iA)}
        iF=last_i(s,sg,o,j,excl=iA); cand["fan(latest i to j)"]=None if iF is None or iF==iA else (iF,j)
        # forward chain: line from j? no. Next-later: from iA's next major swing to j
        for nm,cd in cand.items():
            if cd is None: C[f"{nm} none, shown={n}"]+=1; continue
            Lc=L_(s,sg,*cd); C[f"{nm} matches other shown, shown={n}"]+=any(same(Lc[0],Lc[1],p) for p in other)
            if hitA and n==2: C[f"{nm} matches other | A hit, shown=2"]+=any(same(Lc[0],Lc[1],p) for p in other)
        if hitA and n==2: C["A hit & shown=2"]+=1
for k,v in sorted(C.items()): print(f"  {k:55s} {v}")

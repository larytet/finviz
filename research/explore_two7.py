import numpy as np, collections
from hz_common import windows, X
from rules import order, pxw, same, nice_unit, half_grid_index
def lines_for(w,kind,L=15,K=8,minA=10,tol=5,mx=2,nj=3):
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; U=nice_unit(max(w["high"]),min(w["low"]))
    o,c=pxw(w["open"],w),pxw(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    price=M-s*pp; ords=[order(s,k,top) for k in range(200)]
    J=[k for k in range(199,-1,-1) if ords[k][0]>=L and ords[k][1]>=K][:nj]; out=[]
    for j in J:
        for i in range(0,j-4):
            if min(ords[i])<minA: continue
            a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
            if int((g[i+1:j]<-tol).sum())<=mx:
                if half_grid_index(price[i],U)==half_grid_index(price[j],U): ly=np.full(200,(M-half_grid_index(price[i],U)*U/2)/pp)
                out.append((int(np.floor(X[i])),ly[-1],i,j)); break
        else: out.append(None)
    return out
C=collections.Counter()
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        out=lines_for(w,kind,L=5,K=5)
        o15=lines_for(w,kind)
        tag=len(Lk)
        C[f"n{tag}"]+=1
        for r,(nm,O) in enumerate((("J15",o15),("J5",out))):
            for k in range(3):
                if len(O)>k and O[k] is not None:
                    hit=any(same(O[k][0],O[k][1],p) for p in Lk); C[f"{nm} J[{k}] matches a shown line, shown={tag}"]+=hit
for k,v in sorted(C.items()):
    if k.startswith("n"): print(k,v)
for k,v in sorted(C.items()):
    if not k.startswith("n"): t=int(k[-1]); print(f"  {k:48s} {v/C[f'n{t}']:.3f}")

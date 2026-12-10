"""Kind 1: unit/2 level with the most major body swings (order >= K); tie-breakers."""
import collections, numpy as np, math
from hz_common import windows
from rules import order
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
R=collections.Counter(); n=0
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    kk=round((M-(k1[0]["y1"]+0.5)*pp)/(U/2))
    if math.floor((M-kk*U/2)/pp+1e-9)!=k1[0]["y1"]: continue
    n+=1
    ot=[order(-bt,j,True) for j in range(200)]; ob=[order(bb,j,True) for j in range(200)]
    for K in (7,10,15,20,30,40):
        sw=[(bt[j],j,min(ot[j])) for j in range(200) if min(ot[j])>=K]+[(bb[j],j,min(ob[j])) for j in range(200) if min(ob[j])>=K]
        if not sw: continue
        D=collections.defaultdict(list)
        for v,j,od in sw: D[round(v/(U/2))].append((j,od))
        tb={"count, then total order":lambda k:(len(D[k]),sum(od for _,od in D[k])),
            "count, then most recent":lambda k:(len(D[k]),max(j for j,_ in D[k])),
            "count, then nearest price":lambda k:(len(D[k]),-abs(k*U/2-c[-1])),
            "count, then farthest price":lambda k:(len(D[k]),abs(k*U/2-c[-1])),
            "total order":lambda k:sum(od for _,od in D[k])}
        for nm,f in tb.items(): R[(K,nm)]+= max(D,key=f)==kk
        R[(K,"in tied top count")]+= kk in [k for k in D if len(D[k])==max(len(v) for v in D.values())]
print("kind 1 on grid:", n)
for K in (7,10,15,20,30,40):
    print(f"  K={K:2d}: "+"  ".join(f"{nm}={R[(K,nm)]/n:.3f}" for nm in ("in tied top count","count, then total order","count, then most recent","count, then nearest price","count, then farthest price","total order")))

import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw, original_lines, line_from, gaps_for, pattern_bounces, pattern_reported, classify
def pivots(g,i,Ta,Tb,K,merge):
    n=len(g); cand=[]
    for k in range(i,n):
        if not -Tb<=g[k]<=max(Ta,9): continue
        l=0
        while k-l-1>=0 and g[k-l-1]>=g[k]: l+=1
        r=0
        while k+r+1<n and g[k+r+1]>=g[k]: r+=1
        if k==i: l=n
        o=min(l,r)
        if (g[k]<=Ta and o>=K) or (g[k]<=9 and o>=20): cand.append(k)
    if not merge: return cand
    out=[]
    for k in cand:
        if not out or (k-out[-1]>10 and g[out[-1]:k+1].max()>=15): out.append(k)
        else: pass
    return out
C=collections.Counter(); N=collections.Counter()
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    lines={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    G={}
    for p in lines.values():
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        b=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); G[id(p)]=(sg*(b-line_from(O[id(p)])),i)
    pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]):q for q in w["patterns"] if 4<=q["kind"]<=11}
    for r in [p for p in lines.values() if p["kind"]==2]:
        for s in [p for p in lines.values() if p["kind"]==3]:
            k=classify((r["x1"],r["y1"],r["x2"],r["y2"]),(s["x1"],s["y1"],s["x2"],s["y2"]))[0]
            if not k: continue
            q=pats.get((r["x1"],r["y1"],r["x2"],r["y2"],s["x1"],s["y1"],s["x2"],s["y2"]))
            N["valid"]+=1; N["rep"]+=q is not None
            variants={"base 8/8":(gaps_for(G[id(r)][0],G[id(r)][1],8,8),gaps_for(G[id(s)][0],G[id(s)][1],8,8))}
            for Ta,Tb,K,mg in itertools.product((6,7,8),(8,10),(2,3),(0,1)):
                variants[(Ta,Tb,K,mg)]=(pivots(G[id(r)][0],G[id(r)][1],Ta,Tb,K,mg),pivots(G[id(s)][0],G[id(s)][1],Ta,Tb,K,mg))
            for nm,(tr,ts) in variants.items():
                C[("rep",nm)]+=pattern_reported(tr,ts,G[id(r)][1],G[id(s)][1])==(q is not None)
                if q: C[("b",nm)]+=pattern_bounces(tr,ts,G[id(r)][1],G[id(s)][1])==q["bounces"]
print(dict(N))
for t in ("b","rep"):
    den=N["rep"] if t=="b" else N["valid"]
    best=sorted([(v,k) for k,v in C.items() if k[0]==t],reverse=True)[:6]
    print(t,[(k[1],round(v/den,3)) for v,k in best],"base:",round(C[(t,"base 8/8")]/den,3))

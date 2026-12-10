import numpy as np, collections
from hz_common import windows
from rules import X, pxw, original_lines, line_from, gaps_for, pattern_bounces, pattern_reported, classify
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
            for tol in (5,6,7,8,9,10):
                for gap in (3,5,8):
                    tr=gaps_for(G[id(r)][0],G[id(r)][1],tol,gap); ts=gaps_for(G[id(s)][0],G[id(s)][1],tol,gap)
                    rep=pattern_reported(tr,ts,G[id(r)][1],G[id(s)][1]); C[("rep",tol,gap)]+=rep==(q is not None)
                    if q: C[("b",tol,gap)]+=pattern_bounces(tr,ts,G[id(r)][1],G[id(s)][1])==q["bounces"]
            N["valid"]+=1; N["rep"]+=q is not None
print(dict(N))
for t in ("b","rep"):
    best=sorted([(v,k) for k,v in C.items() if k[0]==t],reverse=True)[:5]
    print(t,[(k[1:],round(v/(N["rep"] if t=="b" else N["valid"]),3)) for v,k in best], "default(8,8):",round(C[(t,8,8)]/(N["rep"] if t=="b" else N["valid"]),3))

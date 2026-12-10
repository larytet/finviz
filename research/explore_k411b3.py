import numpy as np, collections, math, os
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
def runs_rule(reps_a,reps_b,ia,ib,K=2):
    later=max(ia,ib); s=sorted([(r,0) for r in reps_a if r<200-K]+[(r,1) for r in reps_b if r<200-K]); s=[t for t in s if t[0]>=later]
    return max(3,1+sum(1 for x,y in zip(s,s[1:]) if x[1]!=y[1]) if s else 0)
C=collections.Counter()
for w in windows():
    st=w.get("_set","?")
    L={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for q in w["patterns"]:
        if not 4<=q["kind"]<=11: continue
        a=L.get((q["x1"],q["y1"],q["x2"],q["y2"])); b=L.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not a or not b: continue
        R={}
        for nm,p in (("a",a),("b",b)):
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
            body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,sl=O[id(p)]; g=sg*(body-(y0+sl*(X-x0)))
            R[nm]=(gaps_for(g,i),gaps_for(g[:197],i,tol=9),i)
        C["n"]+=1
        C["runs rule, tol 8 touches"]+=runs_rule(R["a"][0],R["b"][0],R["a"][2],R["b"][2])==q["bounces"]
        C["runs rule, tol 9 touches (last 3 ignored)"]+=runs_rule(R["a"][1],R["b"][1],R["a"][2],R["b"][2])==q["bounces"]
        C["max(3, ceil mean of Finviz counts)"]+=max(3,math.ceil((a["bounces"]+b["bounces"])/2))==q["bounces"]
n=C.pop("n"); [print(f"  {k:44s} {v}/{n} = {v/n:.3f}") for k,v in C.items()]

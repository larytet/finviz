import numpy as np, collections, math
from hz_common import windows, X, pxw
from rules import original_lines, gaps_for
C=collections.Counter(); n=0; rows=[]
for w in windows():
    L={(p["x1"],p["y1"],p["x2"],p["y2"]):p for p in w["patterns"] if p["kind"] in (2,3)}
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    for q in w["patterns"]:
        if not 4<=q["kind"]<=11: continue
        a=L.get((q["x1"],q["y1"],q["x2"],q["y2"])); b=L.get((q["x3"],q["y3"],q["x4"],q["y4"]))
        if not a or not b: continue
        n+=1; ba,bb=a["bounces"],b["bounces"]; B=q["bounces"]
        xs=max(a["x1"],b["x1"]); s0=int(np.ceil(xs*199/600))
        # touches of each component after the later start
        cnt=[]
        for p in (a,b):
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
            body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); x0,y0,sl=O[id(p)]; g=sg*(body-(y0+sl*(X-x0)))
            reps=gaps_for(g,i); cnt.append(sum(r>=s0 for r in reps))
        rules={"ceil mean":math.ceil((ba+bb)/2),"floor mean":(ba+bb)//2,"min":min(ba,bb),"max":max(ba,bb),"later line":(a if a["x1"]>=b["x1"] else b)["bounces"],
               "earlier line":(a if a["x1"]<b["x1"] else b)["bounces"],"res":ba,"sup":bb,"touches after later start sum":sum(cnt),"after later start max":max(cnt),
               "after later start min":min(cnt), "ceil mean after later start":math.ceil(sum(cnt)/2), "sum-2":ba+bb-2,"sum-1":ba+bb-1}
        for k,v in rules.items(): C[k]+=v==B
        rows.append((B,ba,bb,q["kind"]))
print("two-line patterns with components:",n)
for k,v in sorted(C.items(),key=lambda t:-t[1]): print(f"  {k:32s} {v/n:.3f}")
M=collections.Counter((r[0],min(r[1],r[2]),max(r[1],r[2])) for r in rows); print("(B, min, max) most common:",M.most_common(15))

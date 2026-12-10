import numpy as np, collections
from hz_common import windows
from rules import classify
C=collections.Counter(); ex=[]
for w in windows():
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]):q["kind"] for q in w["patterns"] if 4<=q["kind"]<=11}
    for r in R:
        for s in S:
            k,w0,w1=classify((r["x1"],r["y1"],r["x2"],r["y2"]),(s["x1"],s["y1"],s["x2"],s["y2"]))
            rep=pats.get((r["x1"],r["y1"],r["x2"],r["y2"],s["x1"],s["y1"],s["x2"],s["y2"]))
            key="valid" if k else ("crossed" if k is None else "diverging")
            C[(key,"reported" if rep else "not reported")]+=1
            if k and rep and rep!=k: C["kind mismatch"]+=1
            if k and not rep: ex.append((w.get("ticker"),k,round(w0,1),round(w1,1),r["x1"],s["x1"],r["status"],s["status"]))
for k,v in sorted(C.items(),key=str): print(" ",k,v)
for e in ex[:15]: print("  missing:",e)

import numpy as np, collections
from hz_common import windows, X, pxw
from rules import classify, original_lines, gaps_for, line_from
C=collections.Counter()
for w in windows():
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    pats={(q["x1"],q["y1"],q["x2"],q["y2"],q["x3"],q["y3"],q["x4"],q["y4"]) for q in w["patterns"] if 4<=q["kind"]<=11}
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    T={}
    for p in R+S:
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc); g=sg*(body-line_from(O[id(p)])); T[id(p)]=(gaps_for(g,i),i)
    for r in R:
        for s in S:
            k,w0,w1=classify((r["x1"],r["y1"],r["x2"],r["y2"]),(s["x1"],s["y1"],s["x2"],s["y2"]))
            if not k: continue
            rep=(r["x1"],r["y1"],r["x2"],r["y2"],s["x1"],s["y1"],s["x2"],s["y2"]) in pats
            (ta,ia),(tb,ib)=T[id(r)],T[id(s)]; later=max(ia,ib)
            for K in (0,2):
                seq=sorted([(b,0) for b in ta]+[(b,1) for b in tb]); seq=[t for t in seq if later<=t[0]<200-K]
                runs=1+sum(1 for a,b in zip(seq,seq[1:]) if a[1]!=b[1]) if seq else 0
                C[(K,"reported" if rep else "not",min(runs,5))]+=1
for K in (0,2):
    print("cut",K)
    for st in ("reported","not"): print("  ",st,[C[(K,st,r)] for r in range(6)],"(runs 0..5+)")

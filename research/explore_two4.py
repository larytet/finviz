import numpy as np, collections
from hz_common import windows
from rules import pair_table, same
R=collections.defaultdict(list)
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if not Lk: continue
        T=sorted(pair_table(w,kind),key=lambda d:-d["score"])
        # dedupe: keep first of near-identical lines
        U=[]
        for d in T:
            if not any(abs(d["x1"]-u["x1"])<=6 and abs(d["y2"]-u["y2"])<=8 for u in U): U.append(d)
        for p in Lk:
            tag="single" if len(Lk)==1 else ("2-later" if p["x1"]==max(q["x1"] for q in Lk) else "2-earlier")
            rk=next((k for k,d in enumerate(U) if same(d["x1"],d["y2"],p)),None)
            R[tag].append(99 if rk is None else rk)
for k,v in R.items():
    v=np.array(v); print(k,len(v)," rank0",np.mean(v==0).round(3)," rank<=1",np.mean(v<=1).round(3)," rank<=2",np.mean(v<=2).round(3)," rank<=4",np.mean(v<=4).round(3)," missing",np.mean(v==99).round(3))

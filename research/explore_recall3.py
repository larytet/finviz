import numpy as np, collections, rules
from hz_common import windows
from rules import order, same
orig=rules.order
res=collections.Counter()
Ws=list(windows())
for L in (10,7,5,3,0):
    for kind in (2,3):
        pass
    hit=tot=rec=0
    for w in Ws:
        for kind in (2,3):
            f=[p for p in w["patterns"] if p["kind"]==kind]
            if not f: continue
            T=rules.pair_table(w,kind,minA=0)
            T=[t for t in T if t["oi"][1]>=10 and t["oi"][0]>=L]
            if not T: tot+=1; continue
            b=max(T,key=lambda t:t["score"]); st=max(f,key=lambda p:p["strength"])
            tot+=1; hit+=same(b["x1"],b["y2"],st)
    print("anchor left order >=",L,"strongest-line hit %.3f"%(hit/tot))

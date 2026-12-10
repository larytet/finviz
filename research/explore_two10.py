import numpy as np, collections
from hz_common import windows
from rules import order
from pairs_common import identified_pairs
C=collections.Counter(); N=collections.Counter()
for w in windows():
    P=identified_pairs(w)
    for d in P:
        kind=d["p"]["kind"]; Lk=[p for p in w["patterns"] if p["kind"]==kind]
        tag="single" if len(Lk)==1 else ("2-later" if d["p"]["x1"]==max(p["x1"] for p in Lk) else "2-earlier")
        oi=order(d["body"],d["i"],d["top"]); N[tag]+=1
        C[(tag,"anchor = extreme of [i,end]")]+= oi[1]>=199-d["i"]
        C[(tag,"anchor = window extreme")]+= oi[1]>=199-d["i"] and oi[0]>=d["i"]
        C[(tag,"anchor = extreme of [i,end] excluding last 5")]+= oi[1]>=194-d["i"]
for k,v in sorted(C.items()): print(f"  {k[0]:10s} {k[1]:45s} {v}/{N[k[0]]} = {v/N[k[0]]:.3f}")

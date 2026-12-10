import numpy as np, collections, os
from hz_common import windows
from rules import same, select_line_score
N=collections.Counter(); C=collections.Counter(); n=0
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        N[len(Lk)]+=1
        if not Lk: continue
        n+=1; s=select_line_score(w,kind)
        if s is None: continue
        best=max(Lk,key=lambda p:p["strength"])
        C["matches strongest"]+=same(s[2],s[3],best); C["matches any shown"]+=any(same(s[2],s[3],p) for p in Lk)
print("lines per window-kind:",sorted(N.items())); print(n, {k:round(v/n,3) for k,v in C.items()})

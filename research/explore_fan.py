import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs_px
from rules import pair_table
C=collections.Counter()
for w in windows():
    ids=identified_pairs_px(w)
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        L=sorted([d for d in ids if d["p"]["kind"]==kind],key=lambda d:-d["p"]["strength"])
        if len(f)!=len(L) or not L: continue
        a=L[0]; T=pair_table(w,kind)
        # fan candidates through a's j: other anchors with cb<=2
        fan=[t for t in T if t["j"]==a["j"] and t["i"]!=a["i"] and t["cb"]<=2]
        chain=[t for t in T if t["i"]==a["j"] and t["cb"]<=2]
        two=len(f)==2
        C[("fan avail",bool(fan),two)]+=1; C[("chain avail",bool(chain),two)]+=1
print(sorted(C.items(),key=str))

import numpy as np, collections
from hz_common import windows
from rules import pair_table, order
from pairs_common import identified_pairs_px
F=collections.Counter(); M=collections.Counter(); S=collections.Counter(); n=0
for w in windows():
    ids={d["p"]["kind"]:d for d in identified_pairs_px(w) if d["p"]["strength"]==max(q["strength"] for q in w["patterns"] if q["kind"]==d["p"]["kind"])}
    for kind,d in ids.items():
        T=pair_table(w,kind)
        if not T: continue
        b=max(T,key=lambda t:t["score"]); n+=1
        F[199-d["j"]]+=1; M[199-b["j"]]+=1
        # is a qualifying swing present at 13 bars back?
        o=order(d["body"],186,d["top"]); S["swing_at_13"]+=min(o)>=3
        S["finviz_j13_given_swing"]+=(d["j"]==186) and min(o)>=3; S["mine_j13_given_swing"]+=(b["j"]==186) and min(o)>=3
print("windows",n); print("Finviz j at 13/10/24 back:",F[13],F[10],F[24]," mine:",M[13],M[10],M[24]); print(dict(S))

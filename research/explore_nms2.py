import numpy as np, collections, itertools
from hz_common import windows
from rules import pair_table, same
W=list(windows()); C=collections.Counter(); n2=0; FP=collections.Counter(); n1=0
for w in W:
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if not Lk: continue
        T=pair_table(w,kind)
        if not T: continue
        first=max(T,key=lambda d:d["score"]); hit1=[p for p in Lk if same(first["x1"],first["y2"],p)]
        if not hit1: continue
        other=[p for p in Lk if p is not hit1[0]]
        if len(Lk)==2: n2+=1
        else: n1+=1
        for minA,recent,minJ in itertools.product((3,5,7),(20,30,40),(2,3)):
            T2=[d for d in pair_table(w,kind,recent=recent,minA=minA,minJ=minJ) if d["i"]>first["i"] and not (abs(d["x1"]-first["x1"])<=6 and abs(d["y2"]-first["y2"])<=8)]
            sec=max(T2,key=lambda d:d["score"]) if T2 else None
            if len(Lk)==2: C[(minA,recent,minJ)]+= sec is not None and same(sec["x1"],sec["y2"],other[0])
print("two-line windows (first matched):",n2)
for k,v in sorted(C.items(),key=lambda t:-t[1])[:8]: print(f"  pass B minA {k[0]} recent {k[1]} minJ {k[2]}, anchor after first's anchor: {v}/{n2} = {v/n2:.3f}")

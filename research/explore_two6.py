import numpy as np, collections
from hz_common import windows
C=collections.Counter(); N=collections.Counter()
for w in windows():
    P=w["patterns"]; two=[p for p in P if 4<=p["kind"]<=11]
    def inpat(p,k):
        for q in two:
            if k==2 and abs(q["x1"]-p["x1"])<=1 and abs(q["y2"]-p["y2"])<=2: return True
            if k==3 and abs(q["x3"]-p["x1"])<=1 and abs(q["y4"]-p["y2"])<=2: return True
        return False
    for kind in (2,3):
        Lk=[p for p in P if p["kind"]==kind]
        for p in Lk:
            tag="single" if len(Lk)==1 else ("2-later" if p["x1"]==max(q["x1"] for q in Lk) else "2-earlier")
            N[tag]+=1; C[tag]+=inpat(p,kind)
    N["windows"]+=1; C["windows"]+=len(two)>0
for k in N: print(k, N[k], round(C[k]/N[k],3))
print("example keys of a 2-line pattern:", [sorted(p.keys()) for p in w["patterns"] if 4<=p["kind"]<=11][:1])

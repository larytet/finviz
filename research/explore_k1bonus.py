import numpy as np, collections, math
from hz_common import windows
from rules import pair_table, kind1_level
same=lambda a,b: abs(a["x1"]-b["x1"])<=6 and abs(a["y2"]-b["y2"])<=8
C=collections.Counter()
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    Lt=k1[0]["y1"] if k1 else None; Lm=kind1_level(w)
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"]); T=pair_table(w,kind)
        if not T: continue
        C["n"]+=1
        for src,L in (("oracle",Lt),("mine",Lm)):
            for beta in (0,0.5,1,2,3):
                for tol in (2,8):
                    def sc(t):
                        bonus=beta if (L is not None and abs(t["y2"]-L)<=tol and (t["flat"] or tol>2)) else 0
                        return t["score"]+bonus
                    b=max(T,key=sc); C[(src,beta,tol)]+=same({"x1":b["x1"],"y2":b["y2"]},st)
n=C.pop("n"); print("n",n)
for k in sorted(C): print(k,"%.4f"%(C[k]/n))

import numpy as np, collections
from hz_common import windows, X
from rules import order, pair_table
from pairs_common import identified_pairs
C=collections.Counter(); n=0
for w in windows():
    P=identified_pairs(w)
    for top in (True,False):
        D=[d for d in P if d["top"]==top]
        if not D: continue
        s=D[0]["body"]; o=[order(s,k,top) for k in range(200)]; n+=1
        T={(d["i"],d["j"]) for d in D}; Js={d["j"] for d in D}; Is={d["i"] for d in D}
        tab=pair_table(w,2 if top else 3,minA=10,minJ=1,recent=80)
        if not tab: continue
        b=max(tab,key=lambda d:d["score"]); C["score: j right"]+=b["j"] in Js; C["score: pair right"]+=(b["i"],b["j"]) in T
        for L,K in ((15,5),(15,8),(20,4)):
            c=[k for k in range(199,-1,-1) if o[k][0]>=L and o[k][1]>=K]
            if not c: continue
            jj=c[0]; sub=[d for d in tab if d["j"]==jj]
            C[f"rule j L{L}K{K}: j right"]+=jj in Js
            if sub:
                bi=max(sub,key=lambda d:d["score"]); C[f"rule j L{L}K{K} + score i: pair right"]+=(bi["i"],jj) in T
                # i alternatives: most extreme anchor (max min order), longest with fewest crossings
                bo=max(sub,key=lambda d:(min(d["oi"]),)); C[f"rule j L{L}K{K} + max order i: pair right"]+=(bo["i"],jj) in T
                bc=max(sub,key=lambda d:(-d["cb"],-d["i"])); C[f"rule j L{L}K{K} + fewest cb then earliest i"]+=(bc["i"],jj) in T
                if jj in Js: C[f"rule j L{L}K{K}: given j right, score i right"]+=(bi["i"],jj) in T; C[f"rule j L{L}K{K}: j right count"]+=1
print(n); [print(f"  {k:55s} {v} {v/n:.3f}") for k,v in sorted(C.items())]

import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs
from rules import pair_table
C=collections.Counter()
for w in windows():
    ids=identified_pairs(w)
    for kind in (2,3):
        L=[d for d in ids if d["p"]["kind"]==kind]
        if len(L)<2: continue
        a,b=sorted(L,key=lambda d:-d["p"]["strength"])
        T=pair_table(w,kind)
        if not any(t["i"]==b["i"] and t["j"]==b["j"] for t in T): C["b_not_cand"]+=1; continue
        C["n"]+=1
        def hit(name,cands):
            if cands and max(cands,key=lambda t:t["score"])["i"]==b["i"] and max(cands,key=lambda t:t["score"])["j"]==b["j"]: C[name]+=1
        hit("all_except_a",[t for t in T if (t["i"],t["j"])!=(a["i"],a["j"])])
        hit("diff_i",[t for t in T if t["i"]!=a["i"]])
        hit("diff_i_diff_j",[t for t in T if t["i"]!=a["i"] and t["j"]!=a["j"]])
        hit("diff_i_earlier",[t for t in T if t["i"]<a["i"]])
        hit("diff_i_later",[t for t in T if t["i"]>a["i"]])
        for d in (4,8,12,16,24,32):
            hit(f"diff_i y2>{d}",[t for t in T if t["i"]!=a["i"] and abs(t["y2"]-a["p"]["y2"])>d])
            hit(f"diff_i y2>{d} or x1>{d}",[t for t in T if t["i"]!=a["i"] and (abs(t["y2"]-a["p"]["y2"])>d or abs(t["x1"]-a["p"]["x1"])>3*d)])
        hit("diff_i, far y2",[t for t in T if t["i"]!=a["i"] and abs(t["y2"]-a["p"]["y2"])>8])
        # true b rank among diff_i
        S=sorted([t for t in T if t["i"]!=a["i"]],key=lambda t:-t["score"])
        r=[k for k,t in enumerate(S) if t["i"]==b["i"] and t["j"]==b["j"]][0]; C["rank<=3"]+=r<3
        C["b_i<a_i"]+=b["i"]<a["i"]; C["b.j==a.j"]+=b["j"]==a["j"]; C["b.i==a.j"]+=b["i"]==a["j"]
print(C)

import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs_px
from rules import pair_table, order
C=collections.Counter(); oj=[]; oi=[]
for w in windows():
    for d in identified_pairs_px(w):
        C["n"]+=1; C["unique"]+=d["n_j"]==1
        T=pair_table(w,d["p"]["kind"]); C["cand"]+=any(t["i"]==d["i"] and t["j"]==d["j"] for t in T)
        a=order(d["body"],d["i"],d["top"]); b=order(d["body"],d["j"],d["top"]); oi.append(min(a)); oj.append(b)
        if d["n_j"]==1:
            C["u_cand"]+=any(t["i"]==d["i"] and t["j"]==d["j"] for t in T)
oj=np.array(oj); oi=np.array(oi)
print(dict(C)); print("min order i pct",np.percentile(oi,[5,10,25,50])); print("j left order pct",np.percentile(oj[:,0],[5,10,25,50]),"right",np.percentile(oj[:,1],[5,10,25,50]))

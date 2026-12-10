import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs
C=collections.Counter(); D=[]
for w in windows():
    ids=identified_pairs(w)
    for kind in (2,3):
        L=[d for d in ids if d["p"]["kind"]==kind]
        allk=[p for p in w["patterns"] if p["kind"]==kind]
        C["n_lines_%d"%len(allk)]+=1
        if len(L)<2: continue
        a,b=sorted(L,key=lambda d:-d["p"]["strength"])
        C["pairs"]+=1
        C["same_i"]+= a["i"]==b["i"]; C["same_j"]+= a["j"]==b["j"]
        C["second_i_earlier"]+= b["i"]<a["i"]; C["second_j_earlier"]+= b["j"]<a["j"]
        C["chain_b.i==a.j"]+= b["i"]==a["j"]; C["chain_a.i==b.j"]+= a["i"]==b["j"]
        D.append((a["p"]["strength"]/b["p"]["strength"]))
print(C); print("strength ratio pct",np.round(np.percentile(D,[10,50,90]),2))

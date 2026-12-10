import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs
from rules import pair_table, order
C=collections.Counter(); miss=[]
for w in windows():
    for d in identified_pairs(w):
        kind=d["p"]["kind"]; T=pair_table(w,kind,recent=60,minA=10,minJ=3)
        C["n"]+=1; ok=any(t["i"]==d["i"] and t["j"]==d["j"] for t in T); C["cand"]+=ok
        if not ok:
            oi=order(d["body"],d["i"],d["top"]); oj=order(d["body"],d["j"],d["top"])
            miss.append((min(oi),oj[0],oj[1],199-d["j"],d["j"]-d["i"]))
print(C)
m=np.array(miss); print("misses: min order i, oj_left, oj_right, bars from end, j-i")
for k,nm in enumerate(("min oi","oj_l","oj_r","199-j","j-i")): print(nm, np.percentile(m[:,k],[0,10,25,50,75,90,100]))
print("min oi<10:",(m[:,0]<10).sum()," 199-j>=60:",(m[:,3]>=60).sum(), " oj fails:",((m[:,0]>=10)&(m[:,3]<60)).sum())

import numpy as np, collections
from hz_common import windows
from pairs_common import identified_pairs
from rules import order
rows=collections.defaultdict(list)
for w in windows():
    P=identified_pairs(w)
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        for d in P:
            if d["p"]["kind"]!=kind: continue
            tag="single" if len(Lk)==1 else ("2-later" if d["p"]["x1"]==max(p["x1"] for p in Lk) else "2-earlier")
            oi=order(d["body"],d["i"],d["top"]); oj=order(d["body"],d["j"],d["top"])
            rows[tag].append((d["i"],d["j"],oi[0],oi[1],oj[0],oj[1],d["j"]-d["i"]))
for k,v in rows.items():
    v=np.array(v); print(k,len(v))
    for c,nm in enumerate(["i","j","oi_l","oi_r","oj_l","oj_r","j-i"]): print(f"   {nm:5s}",np.percentile(v[:,c],[10,25,50,75,90]).round(0))

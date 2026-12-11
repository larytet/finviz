import numpy as np, collections
from hz_common import windows
from rules import pair_table, classify, X
from pairs_common import identified_pairs
C=collections.Counter(); VAL=collections.Counter()
for w in windows():
    ids=identified_pairs(w)
    for d in ids:
        p=d["p"]; kind=p["kind"]
        if p["strength"]!=max(q["strength"] for q in w["patterns"] if q["kind"]==kind): continue
        oth=[q for q in w["patterns"] if q["kind"]==5-kind]
        if not oth: continue
        o=max(oth,key=lambda q:q["strength"]); ol=(o["x1"],o["y1"],600,o["y2"])
        T=pair_table(w,kind)
        if not any(t["i"]==d["i"] and t["j"]==d["j"] for t in T): continue
        C["n"]+=1
        for t in T:
            # drawn line of candidate
            y1=t["y2"]-(t["y2"]-(d["body"][t["i"]]))  # anchor y
            ln=(t["x1"],d["body"][t["i"]] if not t["flat"] else t["y2"],600,t["y2"])
            r,s=(ln,ol) if kind==2 else (ol,ln)
            k=classify(r,s)[0]; t["valid"]=k is not None and k>0
        tv=[t for t in T if t["i"]==d["i"] and t["j"]==d["j"]][0]["valid"]; VAL["true_valid"]+=tv; VAL["cand_valid"]+=np.mean([t["valid"] for t in T])
        for beta in (0,0.5,1,2,4):
            b=max(T,key=lambda t:t["score"]+beta*t["valid"]); C[beta]+=b["i"]==d["i"] and b["j"]==d["j"]
print(dict(C)); print("true line valid with Finviz other line %.3f, mean candidate valid %.3f"%(VAL["true_valid"]/C["n"],VAL["cand_valid"]/C["n"]))

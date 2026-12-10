import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, X, order, pair_table, half_grid_index
C=collections.Counter(); R=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"])
        if st["y1"]!=st["y2"]: continue
        C["n"]+=1; top=kind==2; bp=np.maximum(o,c) if top else np.minimum(o,c)
        i=int(np.flatnonzero(np.floor(X)==st["x1"])[0]); lvl=M-(st["y1"]+0.5)*pp; k=round(lvl/(U/2))
        C["anchor rounds to level"]+=half_grid_index(bp[i],U)==k
        js=[j for j in range(140,200) if j>i+4 and half_grid_index(bp[j],U)==k]
        C["some j in last 60 same level"]+=bool(js)
        T=pair_table(w,kind)
        cand=[t for t in T if t["flat"] and abs(t["x1"]-st["x1"])<=6 and abs(t["y2"]-st["y2"])<=8]
        C["flat candidate present"]+=bool(cand)
        if cand:
            S=sorted(T,key=lambda t:-t["score"]); r=min(S.index(t) for t in cand); R.append(r)
            C["flat cand is top"]+=r==0
print(dict(C)); R=np.array(R); print("rank of flat candidate pct",np.percentile(R,[25,50,75,90]))

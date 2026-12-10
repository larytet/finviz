import numpy as np, collections, copy
from hz_common import windows
from rules import pair_table, same
def subwin(w,start):
    v=copy.copy(w)
    for k in ("open","close","high","low"): v[k]=w[k]  # keep pixel mapping
    return v
def short_pass(w,kind,start,minA,recent,minJ):
    T=pair_table(w,kind,recent=recent,minA=0,minJ=minJ)
    T=[d for d in T if d["i"]>=start and min(min(d["oi"][0],d["i"]-start),d["oi"][1])>=minA]
    return max(T,key=lambda d:d["score"]) if T else None
res=collections.defaultdict(lambda:[0,0,0])
for w in windows():
    for kind in (2,3):
        Lk=[p for p in w["patterns"] if p["kind"]==kind]
        if len(Lk)!=2: continue
        later=max(Lk,key=lambda p:p["x1"])
        for start in (60,80,100,120,140):
            for minA in (3,5,7,10):
                b=short_pass(w,kind,start,minA,60,3); r=res[(start,minA)]; r[0]+=1
                if b: r[1]+=same(b["x1"],b["y2"],later); r[2]+=any(same(b["x1"],b["y2"],p) for p in Lk)
for k,v in sorted(res.items(),key=lambda t:-t[1][1])[:10]: print(k, f"later {v[1]/v[0]:.3f} any {v[2]/v[0]:.3f}")

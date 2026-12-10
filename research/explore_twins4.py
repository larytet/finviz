import json, os, glob, numpy as np, sys
from rules import pair_table, X
B=os.path.expanduser("~/fvr/finviz_samples")
def load(t):
    for p in [B+f"/daily_{t}.json"]+glob.glob(B+f"/*/daily_{t}.json"):
        if os.path.exists(p): return json.load(open(p))
for t in ("SPY","IVV","VOO","VTI","BBUS"):
    w=load(t); T=sorted(pair_table(w,2),key=lambda d:-d["score"])
    f=[(p["x1"],p["y2"],round(p["strength"])) for p in w["patterns"] if p["kind"]==2]
    print(t,"Finviz resistances",f)
    for d in T[:8]:
        mark="  <== finviz" if any(abs(d["x1"]-x)<=3 and abs(d["y2"]-y)<=4 for x,y,_ in f) else ""
        print(f"   score {d['score']:.3f} i {d['i']} j {d['j']} x1 {d['x1']} y2 {d['y2']:.1f} flat {d['flat']} cb {d['cb']} ca {d['ca']} t {d['t']} oi {d['oi']} oj {d['oj']} vol_i {w['volume'][d['i']]:.3g} vol_j {w['volume'][d['j']]:.3g}{mark}")

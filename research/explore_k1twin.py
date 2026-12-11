import json, os, glob, numpy as np
from rules import pxw
B=os.path.expanduser("~/fvr/finviz_samples")
def load(t):
    for p in [B+f"/daily_{t}.json"]+glob.glob(B+f"/*/daily_{t}.json"):
        if os.path.exists(p): return json.load(open(p))
for t in ("SPY","IVV","VOO","VTI","BBUS","TLT","SCHQ"):
    w=load(t); k=[p for p in w["patterns"] if p["kind"]==1]
    if not k: continue
    y=k[0]["y1"]+0.5; P={q:pxw(w[q],w) for q in ("open","close","high","low")}; top=np.minimum(P["open"],P["close"]); bot=np.maximum(P["open"],P["close"])
    dt=top-y; db=bot-y   # body top/bottom relative to level (px, + = below level)
    near=[(b,round(float(dt[b]),1),round(float(db[b]),1)) for b in range(200) if min(abs(dt[b]),abs(db[b]))<=8 or (dt[b]<0<db[b])]
    print(f"{t:5s} S {k[0]['strength']:9.1f} row {k[0]['y1']} status {k[0]['status']} | bars touching/straddling (bar, top-y, bottom-y): {len(near)}")
    print("     ",near[:40])

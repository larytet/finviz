import json, os, glob, numpy as np
from fractions import Fraction
B=os.path.expanduser("~/fvr/finviz_samples")
for p in sorted(glob.glob(B+"/new_2026-12-10/daily_*_b1000.json"))[:12]:
    t=os.path.basename(p)[6:-11]
    W={n:json.load(open(B+f"/new_2026-12-10/daily_{t}_b{n}.json")) for n in (100,300,500,1000) if os.path.exists(B+f"/new_2026-12-10/daily_{t}_b{n}.json")}
    print("==",t,{n:(len(w["close"]),w["close"][-1],w["volume"][-1]) for n,w in W.items()})
    for pa in W[1000]["patterns"]:
        if pa["kind"]>11: continue
        row=[]
        for n,w in W.items():
            m=[pb for pb in w["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
            row.append(f"b{n} {m[0]['strength']:.3f}" if m else f"b{n} -")
        print(f"   kind {pa['kind']} x1 {pa['x1']} y2 {pa['y2']}: "+"  ".join(row))

import json, os, glob, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    sc=300/(a["patternsMaxRange"]-a["patternsMinRange"])
    la={k:a[k][-1] for k in ("open","high","low","close","volume")}; lb={k:b[k][-1] for k in ("open","high","low","close","volume")}
    same_prev=all(a[k][-200:-1]==b[k][-200:-1] for k in ("open","high","low","close")); vprev=a["volume"][-200:-1]==b["volume"][-200:-1]
    d={k:round((lb[k]-la[k])*sc,2) for k in ("open","high","low","close")}
    print(f"== {t}: prev bars same {same_prev}, prev vol same {vprev}, last-bar px change {d}, vol ratio {lb['volume']/la['volume']:.3f}, dates {a.get('date',[None])[-1] if 'date' in a else ''}")
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2","x3","y3","x4","y4"))]
        if m and pa["kind"]<12: print(f"   kind {pa['kind']:2d} x1={pa['x1']:3d} y1={pa['y1']:3d} y2={pa['y2']:3d} b={pa['bounces']} st={pa['status']}->{m[0]['status']} S {pa['strength']:.3f} -> ratio {m[0]['strength']/pa['strength']:.5f}")

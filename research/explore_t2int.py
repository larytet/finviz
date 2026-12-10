import json, os, glob, numpy as np, sys
from fractions import Fraction
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
B=os.path.expanduser("~/fvr/finviz_samples")
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    hr,lr=a["patternsMaxRange"],a["patternsMinRange"]; sc=300/(hr-lr); py=lambda p:(hr-p)*sc
    ca,cb=py(a["close"][-1]),py(b["close"][-1]); oa=py(a["open"][-1])
    print(f"== {t} close y {ca:.2f} -> {cb:.2f}  open y {oa:.2f}  high y {py(a['high'][-1]):.2f}->{py(b['high'][-1]):.2f} low y {py(a['low'][-1]):.2f}->{py(b['low'][-1]):.2f} prev close y {py(a['close'][-2]):.2f}")
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
        if m and pa["kind"]<4:
            f=Fraction(m[0]["strength"]/pa["strength"]).limit_denominator(200)
            print(f"   kind {pa['kind']} y1 {pa['y1']} y2 {pa['y2']} x1 {pa['x1']} b {pa['bounces']} st {pa['status']}  ratio {f}  S1 {pa['strength']:.4f}  d_close(t1)={pa['y2']-ca:+.2f}")

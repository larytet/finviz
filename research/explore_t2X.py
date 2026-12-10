import json, os, glob, numpy as np
from fractions import Fraction
B=os.path.expanduser("~/fvr/finviz_samples")
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    hr,lr=a["patternsMaxRange"],a["patternsMinRange"]; sc=300/(hr-lr); py=lambda p:(hr-p)*sc
    c1,c2=py(a["close"][-1]),py(b["close"][-1])
    if abs(c1-c2)<0.05: continue
    print(f"== {t} close y {c1:.3f}->{c2:.3f}  vol x{b['volume'][-1]/a['volume'][-1]:.2f}")
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
        if not m or pa["kind"]>3: continue
        r=m[0]["strength"]/pa["strength"]; f=Fraction(r).limit_denominator(200); ex=abs(float(f)/r-1)<1e-6
        XA=(r*c1-c2)/(r-1) if abs(r-1)>1e-9 else float('nan')   # S ∝ (y - X)
        XB=(c1-r*c2)/(1-r) if abs(r-1)>1e-9 else float('nan')   # S ∝ 1/(y - X)
        print(f"   kind {pa['kind']} y1 {pa['y1']:4d} y2 {pa['y2']:4d} st {pa['status']:2d} r {f} {'exact' if ex else 'NOT'}  X(S~y-X) {XA:8.2f}  X(S~1/(y-X)) {XB:8.2f}")

import json, os, glob, numpy as np
from fractions import Fraction
B=os.path.expanduser("~/fvr/finviz_samples")
rnd=np.random.default_rng(0)
def best(r,maxd):
    f=Fraction(r).limit_denominator(maxd); return f, abs(float(f)-r)/r
errs=[]
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2","x3","y3","x4","y4"))]
        if m and pa["kind"]<12:
            r=m[0]["strength"]/pa["strength"]
            if abs(r-1)<1e-9: continue
            f,e=best(r,200); errs.append(e); print(t,pa["kind"],f"{r:.7f}",f,f"relerr {e:.1e}")
errs=np.array(errs); ctrl=[best(1+rnd.uniform(-0.1,0.1),200)[1] for _ in range(2000)]
print("median rel err real %.1e  random %.1e"%(np.median(errs),np.median(ctrl)))

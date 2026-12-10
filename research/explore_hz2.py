"""Do horizontal levels sit on round PRICES? For each level, price interval from y in [y, y+1) px. For each step d (absolute dollars,
and relative to the canvas grid unit u = range/10), does the interval contain a multiple of d? Chance = width/d (also checked empirically)."""
import collections, numpy as np, math
from hz_common import windows
rng=np.random.default_rng(0)
def has_mult(lo,hi,d): return math.floor(hi/d+1e-9)*d >= lo-1e-9
R=collections.Counter(); n=0
abs_steps=(100,50,25,10,5,2.5,1,0.5,0.25,0.1,0.05)
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; u=(M-m)/10; pp=(M-m)/300
    for p in w["patterns"]:
        if not (p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"])): continue
        n+=1; hi=M-p["y1"]*pp; lo=M-(p["y1"]+1)*pp
        sh=rng.uniform(0,300); clo,chi=M-(sh+1)*pp, M-sh*pp   # control interval
        for rel in (1,0.5,0.25,0.2,0.1):
            d=u*rel; R[("grid",rel,"real")]+=has_mult(lo-m,hi-m,d); R[("grid",rel,"ctrl")]+=has_mult(clo-m,chi-m,d)
        price=(lo+hi)/2
        for d in abs_steps:
            if d>price*0.6 or d<pp*0.3: continue
            R[("abs",d,"n")]+=1; R[("abs",d,"real")]+=has_mult(lo,hi,d); R[("abs",d,"ctrl")]+=has_mult(clo,chi,d)
print("levels:", n)
for rel in (1,0.5,0.25,0.2,0.1): print(f"  multiple of grid unit x{rel:<5}: real {R[('grid',rel,'real')]/n:.3f}  control {R[('grid',rel,'ctrl')]/n:.3f}")
for d in abs_steps:
    k=R[("abs",d,"n")]
    if k: print(f"  multiple of ${d:<6}: n={k:4d} real {R[('abs',d,'real')]/k:.3f}  control {R[('abs',d,'ctrl')]/k:.3f}")

"""Levels vs multiples of the nice_range unit (gridline spacing) and fractions of it."""
import collections, numpy as np, math
from hz_common import windows
rng=np.random.default_rng(0)
def nice_unit(high, low, intervals=10):
    step=(high-low)/intervals; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
def has_mult(lo,hi,d,origin): return math.floor((hi-origin)/d+1e-9)*d+origin >= lo-1e-9
R=collections.Counter(); n=0; exact_px=collections.Counter()
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    for p in w["patterns"]:
        if not (p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"])): continue
        n+=1; hi=M-p["y1"]*pp; lo=M-(p["y1"]+1)*pp; sh=rng.uniform(0,299); clo,chi=M-(sh+1)*pp,M-sh*pp
        for f in (1,2,4,5,10):
            d=U/f; R[(f,"real")]+=has_mult(lo,hi,d,0); R[(f,"ctrl")]+=has_mult(clo,chi,d,0)
        # exact: level price that is a multiple of U/2 -> its pixel floor equals y1?
        for f in (1,2,4,5,10):
            d=U/f; k=round(((lo+hi)/2)/d); yk=(M-k*d)/pp
            exact_px[f]+= math.floor(yk+1e-9)==p["y1"]
print("levels:", n)
for f in (1,2,4,5,10): print(f"  multiple of unit/{f:<2}: real {R[(f,'real')]/n:.3f}  control {R[(f,'ctrl')]/n:.3f}   (nearest multiple floors to y1 exactly: {exact_px[f]/n:.3f})")

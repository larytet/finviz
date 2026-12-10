"""Flat kind 2/3 lines = sloped lines snapped to the nearest unit/2 level? Test: is the start bar's open/close within half a grid step
(unit/4 in price) of the level? Control: a random bar instead of the start bar."""
import collections, numpy as np, math
from hz_common import windows, pxw, X
rng=np.random.default_rng(0)
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
R=collections.Counter(); n=0; rel=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]==p["y2"]:
            n+=1; level=M-(p["y1"]+0.5)*pp
            k=round(level/(U/2)); lev=k*(U/2)      # exact grid level
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); j=rng.integers(0,200)
            for lab,b in (("start bar",i),("random bar",j)):
                d=min(abs(o[b]-lev),abs(c[b]-lev))/(U/4)
                R[(lab,"<=1")]+= d<=1+1e-9; R[(lab,"<=0.5")]+= d<=0.5
                if lab=="start bar": rel.append(d)
            # does the start bar price round to this level?
            R["nearest grid level of start open/close == level"]+= any(round(v/(U/2))==k for v in (o[i],c[i]))
print("flat kind 2/3 lines:", n)
for k,v in sorted(R.items(), key=str): print(f"  {k}: {v/n:.3f}")
print("  start-bar distance in half-steps quantiles", np.percentile(rel,[10,25,50,75,90,95]).round(2))

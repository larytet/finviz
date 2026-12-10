import collections, numpy as np, math
from hz_common import windows
from rules import nice_unit, half_grid_index, select_line, same
R=collections.Counter(); off=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    for kind in (2,3):
        L=[p for p in w["patterns"] if p["kind"]==kind]
        if not L: continue
        best=max(L,key=lambda p:p["strength"]); flat=best["y1"]==best["y2"]
        s=select_line(w,kind); R[("strongest flat" if flat else "strongest sloped","n")]+=1
        R[("strongest flat" if flat else "strongest sloped","hit")]+= s is not None and same(s[2],s[3],best)
        if s: R[("selector returns flat","n")]+= abs(s[3]-0)>=0 and False
    for p in w["patterns"]:
        if p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"]):
            price=M-(p["y1"]+0.5)*pp; k=half_grid_index(price,U)
            if math.floor((M-k*U/2)/pp+1e-9)!=p["y1"]:
                off.append(((price/(U/2))%1, (U/2)/pp, M-m, U))
for g in ("strongest sloped","strongest flat"): print(g, R[(g,"hit")], "/", R[(g,"n")], "=", round(R[(g,"hit")]/R[(g,"n")],3))
a=np.array(off); print("levels off the half-grid:", len(a))
print("  fractional position between half-gridlines (0..1) quantiles", np.percentile(a[:,0],[10,25,50,75,90]).round(2))
print("  half-step size in px quantiles", np.percentile(a[:,1],[10,50,90]).round(1))
print("  fraction near quarter (0.4-0.6):", np.mean((a[:,0]>0.4)&(a[:,0]<0.6)).round(2))

import numpy as np, collections, math
from hz_common import windows, X, pxw
from rules import nice_unit, half_grid_index
from pairs_common import identified_pairs
C=collections.Counter(); n=0
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    n+=1; M=w["patternsMaxRange"]; pp=(M-w["patternsMinRange"])/300; U=nice_unit(max(w["high"]),min(w["low"]))
    snap=lambda ypx: math.floor((M-half_grid_index(M-(ypx+0.5)*pp,U)*U/2)/pp+1e-9)
    tgt=k1[0]["y1"]; L=[p for p in w["patterns"] if p["kind"] in (2,3)]
    C["any line anchor y1 snaps to level"]+=any(snap(p["y1"])==tgt for p in L)
    C["any line end y2 snaps"]+=any(snap(p["y2"])==tgt for p in L)
    C["flat line at level"]+=any(p["y1"]==p["y2"]==tgt for p in L)
    P=identified_pairs(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    C["any identified second point snaps"]+=any(snap(d["body"][d["j"]])==tgt for d in P)
    C["last close snaps"]+=snap(Pc[-1])==tgt
    C["any of anchor/end/j"]+=any(snap(p["y1"])==tgt or snap(p["y2"])==tgt for p in L) or any(snap(d["body"][d["j"]])==tgt for d in P)
    # random baseline: number of half-grid levels on canvas
    C["(levels on canvas, sum)"]+=int(round(300*pp/(U/2)))
print("windows with kind 1:",n)
for k,v in C.items(): print(f"  {k:40s} {v/n:.3f}")

import collections, numpy as np, math
from hz_common import windows
from rules import nice_unit
C=collections.defaultdict(collections.Counter)
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    k=round((M-m)/U)   # gridline intervals on the canvas
    for p in w["patterns"]:
        if p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"]):
            price=M-(p["y1"]+0.5)*pp
            on2=math.floor((M-round(price/(U/2))*U/2)/pp+1e-9)==p["y1"]; on4=math.floor((M-round(price/(U/4))*U/4)/pp+1e-9)==p["y1"]
            on1=math.floor((M-round(price/U)*U)/pp+1e-9)==p["y1"]
            C[k]["n"]+=1; C[k]["on U/2"]+=on2; C[k]["on U/4 only"]+=on4 and not on2; C[k]["neither"]+= not on4; C[k]["odd quarter (U/4 not U/2)"]+=0
            C[k]["on U"]+=on1
for k in sorted(C):
    n=C[k]["n"]; print(f"canvas spans {k:2d} gridline units (half-step {300/(2*k):5.1f} px): n={n:3d}  on U {C[k]['on U']/n:.2f}  on U/2 {C[k]['on U/2']/n:.2f}  on U/4 only {C[k]['on U/4 only']/n:.2f}  neither {C[k]['neither']/n:.2f}")

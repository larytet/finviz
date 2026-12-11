import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, X, order, half_grid_index
C=collections.Counter(); A=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]!=p["y2"]: continue
        top=p["kind"]==2; bp=np.maximum(o,c) if top else np.minimum(o,c); by=(M-bp)/pp
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); y=p["y1"]+0.5
        lvl=M-y*pp; ongrid=abs(lvl/(U/2)-round(lvl/(U/2)))*(U/2)/pp<1.0
        oi=order(by,i,top)
        d_anchor=by[i]-y  # px
        # nearest-level of anchor in U/2 units
        A.append((ongrid, d_anchor, d_anchor*pp/(U/2), min(oi), (U/2)/pp))
A=np.array(A,float); print("flat lines",len(A),"on grid",A[:,0].mean())
g=A[:,0]==1
print("anchor - level px (on grid): pct",np.round(np.percentile(A[g,1],[5,25,50,75,95]),1))
print("anchor - level in U/2 units (on grid):",np.round(np.percentile(A[g,2],[5,25,50,75,95]),2))
print("U/2 in px:",np.round(np.percentile(A[:,4],[5,25,50,75,95]),1))
print("off-grid: anchor - level px",np.round(np.percentile(A[~g,1],[5,25,50,75,95]),1))
print("share |anchor-level| <= U/4 (on grid)",np.mean(np.abs(A[g,2])<=0.5))

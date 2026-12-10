"""Flat lines: among bars whose open/close (or body edge, or swing) rounds to the true level, which one is the start bar?"""
import collections, numpy as np, math
from hz_common import windows, pxw, X
from rules import nice_unit, half_grid_index, order
R=collections.Counter(); n=0; pos=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c,h,l=(np.array(w[k],float) for k in ("open","close","high","low"))
    for p in w["patterns"]:
        if not (p["kind"] in (2,3) and p["y1"]==p["y2"]): continue
        k=half_grid_index(M-(p["y1"]+0.5)*pp,U); i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); n+=1
        top=p["kind"]==2; body=np.maximum(o,c) if top else np.minimum(o,c); sp=pxw(body,w)
        ords=[order(sp,j,top) for j in range(200)]
        oc=np.array([half_grid_index(o[j],U)==k or half_grid_index(c[j],U)==k for j in range(200)])
        be=np.array([half_grid_index(body[j],U)==k for j in range(200)])
        for nm,mask in (("open|close rounds",oc),("body edge rounds",be)):
            idx=np.flatnonzero(mask)
            if len(idx)==0: R[(nm,"none")]+=1; continue
            R[(nm,"start in set")]+= mask[i]; R[(nm,"start = first")]+= idx[0]==i
            for K in (2,3,5,10,15):
                sw=[j for j in idx if min(ords[j])>=K]
                R[(nm,f"start = first swing>={K}")]+= bool(sw) and sw[0]==i
                R[(nm,f"start = strongest swing (K>={K})")]+= bool(sw) and max(sw,key=lambda j:min(ords[j]))==i
            pos.append(int(np.sum(idx<i)))
print("flat lines:", n)
for k,v in sorted(R.items(), key=lambda t:(t[0][0],-t[1])): print(f"  {k[0]:18s} {k[1]:32s} {v/n:.3f}")
print("  # rounding bars before the start: quantiles", np.percentile(pos,[25,50,75,90]))

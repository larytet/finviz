import numpy as np, collections
from hz_common import windows, X, pxw
from rules import order
rows=[]
for w in windows():
    O,C=pxw(w["open"],w),pxw(w["close"],w)
    for kind,sgn in ((16,1),(17,-1)):
        s=np.minimum(O,C) if sgn==1 else np.maximum(O,C); v=-sgn*s   # v larger = more extreme (higher price for 16)
        h=int(np.argmax(v)); rep=[p for p in w["patterns"] if p["kind"]==kind]
        o=[order(s,k,sgn==1) for k in range(200)]
        # right shoulder: the extreme of bars after the head that is a swing (left order>=5), last such with max value
        R=[k for k in range(h+5,200) if o[k][0]>=5 and o[k][1]>=min(5,199-k) ]
        Lf=[k for k in range(0,h-4) if o[k][1]>=5 and o[k][0]>=min(5,k)]
        r=max(R,key=lambda k:v[k]) if R else None; l=max(Lf,key=lambda k:v[k]) if Lf else None
        f=dict(rep=bool(rep),h=h,r=r,l=l)
        if r is not None and l is not None:
            f.update(dr=(v[h]-v[r]),dl=(v[h]-v[l]),sym=abs(v[l]-v[r]),
                     trough_l=v[h]-min(v[l:h+1]) , trough_r=v[h]-min(v[h:r+1]), rpos=199-r, orr=o[r][1], orl=o[r][0], oll=o[l][0], olr=o[l][1])
            if rep:
                p=rep[0]; f["match_h"]=int(np.flatnonzero(np.floor(X)==p["x2"])[0])==h if (np.floor(X)==p["x2"]).any() else False
                f["match_r"]=int(np.flatnonzero(np.floor(X)==p["x3"])[0])==r if (np.floor(X)==p["x3"]).any() else False
                f["match_l"]=int(np.flatnonzero(np.floor(X)==p["x1"])[0])==l if (np.floor(X)==p["x1"]).any() else False
        rows.append(f)
pos=[r for r in rows if r["rep"]]; neg=[r for r in rows if not r["rep"] and "dr" in r]
print("reported",len(pos)," with candidates", sum("dr" in r for r in pos), " matches h/r/l:", sum(r.get("match_h",0) for r in pos), sum(r.get("match_r",0) for r in pos), sum(r.get("match_l",0) for r in pos))
for k in ("h","dr","dl","sym","trough_l","trough_r","rpos","orr","orl","oll","olr"):
    a=[r[k] for r in pos if k in r]; b=[r[k] for r in neg]
    print(f"  {k:9s} reported {np.round(np.percentile(a,[0,50,100]),1)}  others {np.round(np.percentile(b,[5,50,95]),1)}")

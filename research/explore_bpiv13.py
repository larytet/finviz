import numpy as np, os, sys, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import X
from pairs_common import identified_pairs_px
R=collections.defaultdict(list)
for w in windows():
    for d in identified_pairs_px(w):
        p=d["p"]; sg=1 if d["top"] else -1; i,j=d["i"],d["j"]; raw=d["body"]; b=np.floor(raw)
        a=(b[j]-b[i])/(np.floor(X[j])-np.floor(X[i]))
        for nm,body,xx in (("floor/floorX",b,np.floor(X)),("raw/floorX",raw,np.floor(X)),("floor/X",b,X),("raw/X",raw,X)):
            ly=b[i]+a*(xx-np.floor(X[i])); g=sg*(body-ly)
            R[nm].append(max(2,len(fp._bounce_bars(g,i,j)))==p["bounces"])
        R["nj==1" if d["n_j"]==1 else "nj>1"].append(R["floor/floorX"][-1])
        R["status%+d"%p["status"]].append(R["floor/floorX"][-1])
        R["slope>0.3" if abs(a)>0.3 else "slope<=0.3"].append(R["floor/floorX"][-1])
for k,v in R.items(): print(f"{k:14s} n {len(v):5d} acc {np.mean(v):.3f}")

import numpy as np
from hz_common import windows
R=[]
for w in windows():
    for p in w["patterns"]:
        if p["kind"] in (2,3): R.append((p["strength"],p["kind"],p["bounces"],p["x1"],p["y1"],p["y2"],w.get("ticker","?")))
R.sort()
for r in R[-25:]: print(r)
import collections
b=collections.defaultdict(list)
for r in R: b[r[2]].append(np.log10(r[0]))
for k in sorted(b): print("bounces",k,len(b[k]),"log10 S median %.2f  p10 %.2f p90 %.2f"%(np.median(b[k]),np.percentile(b[k],10),np.percentile(b[k],90)))

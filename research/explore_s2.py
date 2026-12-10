import numpy as np
from load import load_windows
from feats import features
W = [w for w in load_windows() if w["patterns"]]
R=[]
for w in W:
    for p in w["patterns"]:
        if p["kind"] in (2,3):
            f=features(w,p); R.append((p["bounces"], p["strength"], f["L"], f["dy"], p["status"], w["ticker"], p["kind"], f["end_gap"]))
R.sort()
import collections
by=collections.defaultdict(list)
for r in R: by[r[0]].append(r)
for b in sorted(by):
    s=np.array([r[1] for r in by[b]]); print(b, len(s), "median", np.median(s).round(0), "p10/p90", np.percentile(s,[10,90]).round(0))
print("bounces=2 sample (strength, L, dy, status, end_gap):")
for r in sorted(by[2], key=lambda r:r[1])[::12]: print(f"  {r[1]:12.2f} L={r[2]:4d} dy={r[3]:4d} st={r[4]:+d} gap={r[7]:6.1f} {r[5]} k{r[6]}")
L=np.array([r[2] for r in by[2]]); s=np.log([r[1] for r in by[2]]); print("b=2 corr log s vs log L", np.corrcoef(np.log(L),s)[0,1].round(2))

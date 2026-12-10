import numpy as np, os, sys, collections, json, glob, re
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw
st=fp.status_from_distance
rows=[]
for w in windows():
    c=pxw(w["close"],w); o=pxw(w["open"],w); h=pxw(w["high"],w); l=pxw(w["low"],w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3): continue
        sg=1 if p["kind"]==2 else -1
        d=sg*(c[-1]-p["y2"])
        rows.append((p["status"],d,sg*(o[-1]-p["y2"]),sg*(h[-1]-p["y2"]),sg*(l[-1]-p["y2"]),sg*(c[-2]-p["y2"]),p,w))
print("n",len(rows),"acc %.4f"%np.mean([st(r[1])==r[0] for r in rows]))
bad=[r for r in rows if st(r[1])!=r[0]]
print("errors",len(bad))
C=collections.Counter((st(r[1]),r[0]) for r in bad); print(C.most_common(12))
print("distances of errors:",sorted(round(r[1],1) for r in bad)[:80])
# per status, min/max distance
for s in (-2,-1,0,1,2):
    d=np.array([r[1] for r in rows if r[0]==s]); print(s,"n",len(d),"dist pct 1/5/50/95/99",np.round(np.percentile(d,[1,5,50,95,99]),1))

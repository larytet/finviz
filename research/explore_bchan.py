import os, sys, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw, original_lines, line_from
C=collections.Counter()
for w in windows():
    O=original_lines(w); Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    chan={(q["x1"],q["y1"]) for q in w["patterns"] if q["kind"] in (9,10,11)}|{(q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or (p["x1"],p["y1"]) not in chan: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); sg=1 if p["kind"]==2 else -1
        body=np.minimum(Po,Pc) if sg==1 else np.maximum(Po,Pc)
        go=sg*(body-line_from(O[id(p)])); gd=sg*(body-(p["y1"]+0.5+(p["y2"]-p["y1"])/(600-p["x1"])*(X-p["x1"])))
        C["n"]+=1; C["original"]+=max(2,len(fp._bounce_bars(go,i,-1)))==p["bounces"]; C["drawn"]+=max(2,len(fp._bounce_bars(gd,i,-1)))==p["bounces"]
print(dict(C))

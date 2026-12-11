import os, sys, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp, evaluate as ev
from hz_common import windows
C=collections.Counter(); DY=[]
for w in windows():
    mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    for kind in (2,3):
        m=[p for p in mine if p["kind"]==kind]; f=[p for p in w["patterns"] if p["kind"]==kind]
        if not m or not f: continue
        mt=[p for p in f if ev.same_line(m[0],p)]
        if not mt: continue
        p=mt[0]; dx=m[0]["x1"]-p["x1"]; dy2=m[0]["y2"]-p["y2"]; dy1=m[0]["y1"]-p["y1"]
        ch=any(q["kind"] in (9,10,11) for q in w["patterns"])
        key=("x1 same" if dx==0 else "x1 differs")+(" y2 exact+-1" if abs(dy2)<=1 else " y2 off")+(" chan" if ch else "")
        C[key]+=1
        if dx==0 and abs(dy2)>1: DY.append(dy2)
for k,v in sorted(C.items()): print(f"{k:32s} {v}")
print("y2 differences when x1 same:",collections.Counter(DY).most_common(12))

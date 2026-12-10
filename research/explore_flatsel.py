import sys, numpy as np, collections
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
same=lambda a,b: abs(a["x1"]-b["x1"])<=6 and abs(a["y2"]-b["y2"])<=8
C=collections.Counter()
for w in windows():
    mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"]); m=[p for p in mine if p["kind"]==kind]
        tf="flat" if st["y1"]==st["y2"] else "sloped"; mf=("flat" if m[0]["y1"]==m[0]["y2"] else "sloped") if m else "none"
        C[(tf,mf)]+=1; C[(tf,mf,"hit")]+=bool(m) and same(m[0],st)
for k in sorted(C,key=str): print(k,C[k])

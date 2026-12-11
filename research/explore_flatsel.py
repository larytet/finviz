import os, sys, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp, evaluate as ev
from hz_common import windows
C=collections.Counter()
for w in windows():
    mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"]); m=[p for p in mine if p["kind"]==kind]
        fl="flat" if st["y1"]==st["y2"] else "sloped"; ok=bool(m) and ev.same_line(m[0],st)
        C[fl,"n"]+=1; C[fl,"hit"]+=ok
        if m: C[fl,"ours flat"]+= m[0]["y1"]==m[0]["y2"]
        if m and not ok and fl=="flat": C["flat miss: ours sloped" if m[0]["y1"]!=m[0]["y2"] else "flat miss: ours flat elsewhere"]+=1
        if m and not ok and fl=="sloped": C["sloped miss: ours flat" if m[0]["y1"]==m[0]["y2"] else "sloped miss: ours sloped"]+=1
for k,v in sorted(C.items(),key=str): print(k,v)

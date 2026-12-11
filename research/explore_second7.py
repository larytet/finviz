import os, sys, inspect, numpy as np, collections, math
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
from rules import X
src=inspect.getsource(fp._select_line).replace("    if not scored:","    LAST.append((top, scored, body, pixel_body))\n    if not scored:")
LAST=[]; fp.LAST=LAST; exec(src, fp.__dict__)
same=lambda x1,y2,p: abs(x1-p["x1"])<=6 and abs(y2-p["y2"])<=8
C=collections.Counter()
for w in windows():
    LAST.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
    for top,scored,body,pb in LAST:
        kind=2 if top else 3; f=sorted([p for p in w["patterns"] if p["kind"]==kind],key=lambda p:-p["strength"])
        def ends(t):
            _,_,i,j,flat,level=t
            if flat: y2=math.floor(level+1e-9)
            else:
                x0,y0=math.floor(X[i]),math.floor(body[i]); sl=(math.floor(body[j])-y0)/(math.floor(X[j])-x0); y2=math.floor(y0+sl*(600-x0)+1e-9)
            return int(math.floor(X[i])),y2
        ranked=sorted(scored,key=lambda t:-t[0])
        if not ranked: continue
        first=ends(ranked[0]); second=None
        for t in ranked[1:]:
            e=ends(t)
            if abs(e[0]-first[0])>6 or abs(e[1]-first[1])>8: second=(e,t[0]-ranked[0][0]); break
        C["n"]+=1; C["finviz two"]+=len(f)>=2
        if len(f)>=2 and second:
            C["second matches finviz 2nd"]+=same(*second[0],f[1]); C["second matches any finviz line"]+=any(same(*second[0],p) for p in f)
        if second: C["gap<0.5 & two"]+= (second[1]>-0.5) and len(f)>=2; C["gap<0.5"]+= second[1]>-0.5
for k,v in C.items(): print(k,v)

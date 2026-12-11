import numpy as np, collections, os, sys
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows, pxw
from rules import X, order
C=collections.Counter(); L=[]
for w in windows():
    o,c=pxw(w["open"],w),pxw(w["close"],w)
    for kind in (2,3):
        f=[q for q in w["patterns"] if q["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda q:q["strength"])
        if st["y1"]==st["y2"]: continue
        top=kind==2; s=np.floor(np.minimum(o,c) if top else np.maximum(o,c))
        i=int(np.flatnonzero(np.floor(X)==st["x1"])[0]); oi=order(s,i,top)
        chan=any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(st["x1"],st["y1"]) or (q["x3"],q["y3"])==(st["x1"],st["y1"])) for q in w["patterns"])
        onbody=abs(s[i]-st["y1"])<=1
        if min(oi)>=10: C["anchor order>=10"]+=1; continue
        C[("low order", "channel" if chan else "no channel", "y1 on body" if onbody else "y1 off body")]+=1
        L.append(oi)
for k,v in sorted(C.items(),key=str): print(k,v)
L=np.array(L); print("low-order anchors: left>=10",np.mean(L[:,0]>=10).round(3),"right>=10",np.mean(L[:,1]>=10).round(3),"min order hist",np.bincount(np.minimum(L.min(1),10)))
# check neighbours: is there a bar within +-2 with order>=10?

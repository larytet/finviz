import numpy as np
from hz_common import windows
from rules import original_lines
A=[]
for w in windows():
    O=original_lines(w)
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    ch={(q["x1"],q["y1"],q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
    for r in R:
        for s in S:
            d=abs(O[id(r)][2]-O[id(s)][2]); A.append((d,(r["x1"],r["y1"],s["x1"],s["y1"]) in ch, r["y1"]==r["y2"] and s["y1"]==s["y2"]))
A=np.array(A,float); print("pairs",len(A),"channel",int(A[:,1].sum()))
for t in (0.02,0.04,0.06,0.08,0.1,0.12,0.15):
    pred=A[:,0]<t; print(t,"acc %.4f"%np.mean(pred==(A[:,1]==1)),"fp",int((pred&(A[:,1]==0)).sum()),"fn",int((~pred&(A[:,1]==1)).sum()))
ch=A[A[:,1]==1,0]; nc=A[A[:,1]==0,0]
print("channel pairs slope diff max %.4f; non-channel pairs below 0.1: %d (min %.4f)"%(ch.max(),(nc<0.1).sum(),nc.min()))
from rules import X, pxw
import collections
C=collections.Counter()
for w in windows():
    O=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close")}
    R=[p for p in w["patterns"] if p["kind"]==2]; S=[p for p in w["patterns"] if p["kind"]==3]
    ch={(q["x1"],q["y1"],q["x3"],q["y3"]) for q in w["patterns"] if q["kind"] in (9,10,11)}
    def onbody(p):
        b=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); return int(np.floor(P["open"][b]))==p["y1"] or int(np.floor(P["close"][b]))==p["y1"]
    for r in R:
        for s in S:
            d=abs(O[id(r)][2]-O[id(s)][2])
            if d<0.1 and (r["x1"],r["y1"],s["x1"],s["y1"]) not in ch:
                C["fp pairs"]+=1; C["both on body"]+=onbody(r) and onbody(s); C["flat both"]+=(r["y1"]==r["y2"] and s["y1"]==s["y2"])
                C["other 4-11 with r"]+=any(q["kind"] in range(4,12) and (q["x1"],q["y1"])==(r["x1"],r["y1"]) for q in w["patterns"])
                C["multiple lines of a kind"]+=(len(R)>1 or len(S)>1)
print(dict(C))

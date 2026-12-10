import numpy as np, itertools
from hz_common import windows
from rules import X, pxw, order
W=[]
for w in windows():
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    truth={q["kind"]:q for q in w["patterns"] if q["kind"] in (16,17)}
    for kind in (16,17):
        top=kind==16; b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-b if top else b
        o=[order(b,k,top) for k in range(200)]; H=int(np.argmax(v))
        lines=[p for p in w["patterns"] if p["kind"]==(2 if top else 3)]
        hx=[int(np.flatnonzero(np.floor(X)==p["x1"])[0]) for p in lines]
        W.append(dict(v=v,o=o,H=H,t=truth.get(kind),line_at_head=any(abs(h-H)<=1 for h in hx),
                      line=[p for p,h in zip(lines,hx) if abs(h-H)<=1]))
for R1,L2 in itertools.product((5,10,20),(5,9,20)):
    for need_line in (False,True):
        tp=fp=fn=0
        for d in W:
            v,o,H=d["v"],d["o"],d["H"]; ok=100<=H<=150
            LS=[k for k in range(1,H) if o[k][0]>=k and o[k][1]>=R1]; RS=[k for k in range(H+1,200) if o[k][1]>=199-k and o[k][0]>=L2]
            ok=ok and bool(LS) and bool(RS) and (d["line_at_head"] or not need_line)
            if ok and d["t"]: tp+=1
            elif ok: fp+=1
            elif d["t"]: fn+=1
        print(R1,L2,"line at head" if need_line else "", "tp",tp,"fp",fp,"fn",fn)

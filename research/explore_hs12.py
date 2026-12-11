import numpy as np, collections, itertools
from hz_common import windows
from rules import X, pxw, order
W=[]
for w in windows():
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    truth={q["kind"]:q for q in w["patterns"] if q["kind"] in (16,17)}
    for kind in (16,17):
        top=kind==16; b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-b if top else b  # larger v = more extreme? for top: smaller px = higher
        v=-b if top else b
        o=[order(b,k,top) for k in range(200)]
        H=int(np.argmax(v))
        W.append(dict(kind=kind,v=v,o=o,H=H,t=truth.get(kind)))
def triple(d,R1,L2,pick_ls,pick_rs,hmin,hmax):
    v,o,H=d["v"],d["o"],d["H"]
    if not (hmin<=H<=hmax): return None
    LS=[k for k in range(1,H) if o[k][0]>=k and o[k][1]>=R1]
    RS=[k for k in range(H+1,200) if o[k][1]>=199-k and o[k][0]>=L2]
    if not LS or not RS: return None
    ls=LS[-1] if pick_ls=="latest" else max(LS,key=lambda k:v[k]) if pick_ls=="highest" else LS[0]
    rs=RS[0] if pick_rs=="earliest" else max(RS,key=lambda k:v[k])
    return ls,H,rs
best=[]
for R1,L2,pl,pr,hmin,hmax in itertools.product((5,10,15,20),(5,9,13,20),("latest","highest"),("earliest","highest"),(60,90,100),(150,160,199)):
    tp=fp=fn=ex=0
    for d in W:
        tr=triple(d,R1,L2,pl,pr,hmin,hmax); t=d["t"]
        if tr and t: 
            tp+=1
            xs=[int(np.flatnonzero(np.floor(X)==t["x%d"%k])[0]) for k in (1,2,3)]
            ex+=all(abs(a-b)<=1 for a,b in zip(tr,xs))
        elif tr: fp+=1
        elif t: fn+=1
    best.append((tp-fp*0.5,tp,fp,fn,ex,(R1,L2,pl,pr,hmin,hmax)))
best.sort(reverse=True)
for r in best[:12]: print("tp %d fp %d fn %d exact-points %d"%r[1:5], r[5])

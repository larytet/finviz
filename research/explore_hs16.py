import numpy as np, collections, sys, itertools
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import X, pxw, order
W=[]
for w in windows():
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w)
    truth={q["kind"]:q for q in w["patterns"] if q["kind"] in (16,17)}
    for kind in (16,17):
        top=kind==16; sg=1 if top else -1; b=np.minimum(Po,Pc) if top else np.maximum(Po,Pc); v=-b if top else b
        o=[order(b,k,top) for k in range(200)]; H=int(np.argmax(v))
        W.append(dict(b=b,v=v,o=o,H=H,t=truth.get(kind),c=Pc[-1],sg=sg))
res=[]
for R1,L2,hmin,hmax,stmin,rsmode in itertools.product((5,10,20),(5,9,15,20),(90,100),(150,160),(0,1,2),("earliest","latest","highest")):
    tp=fp_=fn=0
    for d in W:
        v,o,H=d["v"],d["o"],d["H"]
        ok=hmin<=H<=hmax
        if ok:
            LS=[k for k in range(1,H) if o[k][0]>=k and o[k][1]>=R1]; RS=[k for k in range(H+1,200) if o[k][1]>=199-k and o[k][0]>=L2]
            ok=bool(LS) and bool(RS)
            if ok:
                rs=RS[0] if rsmode=="earliest" else RS[-1] if rsmode=="latest" else max(RS,key=lambda k:v[k])
                st=fp.status_from_distance(d["sg"]*(d["c"]-d["b"][rs])); ok=st>=stmin
        if ok and d["t"]: tp+=1
        elif ok: fp_+=1
        elif d["t"]: fn+=1
    res.append((tp/(tp+fp_+fn),tp,fp_,fn,(R1,L2,hmin,hmax,stmin,rsmode)))
res.sort(reverse=True)
for r in res[:8]: print("jaccard %.3f tp %d fp %d fn %d"%r[:4], r[4])

import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, kind1_level
C=collections.Counter()
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1 or "volume" not in w: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c,h,l,v=(np.array(w[k],float) for k in ("open","close","high","low","volume"))
    true=k1[0]["y1"]; C["n"]+=1
    ks=np.arange(math.floor(m/(U/2)),math.ceil(M/(U/2))+1); lv=ks*U/2; ypx=np.floor((M-lv)/pp+1e-9)
    if true not in ypx: continue
    C["on_grid"]+=1
    def prof(lo,hi,wt):
        P=np.zeros(len(ks))
        for a,b,x in zip(lo,hi,wt):
            inb=(lv>=a-U/4)&(lv<=b+U/4)
            if inb.any(): P[inb]+=x/inb.sum()
        return P
    for name,P in (("vol_hl",prof(l,h,v)),("vol_body",prof(np.minimum(o,c),np.maximum(o,c),v)),("time_hl",prof(l,h,np.ones(200))),
                   ("time_body",prof(np.minimum(o,c),np.maximum(o,c),np.ones(200))),("vol_close",prof(c,c,v)),("vol_hl_last100",prof(l[100:],h[100:],v[100:]))):
        C[name+"_max"]+=ypx[np.argmax(P)]==true; C[name+"_min"]+=ypx[np.argmin(np.where(P>0,P,np.inf))]==true
        r=np.argsort(-P); C[name+"_top3"]+=true in ypx[r[:3]]
    C["chance"]+=1/len(ks)
    C["swing_rule"]+=kind1_level(w)==true
print({k:(round(v/C["on_grid"],3) if k not in ("n","on_grid") else v) for k,v in C.items()})

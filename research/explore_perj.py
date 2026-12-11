import numpy as np, collections, math, sys
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import pair_table, X, gaps_for, pxw
cS=fp.STRENGTH_COEF
C=collections.Counter()
same=lambda a,b: abs(a["x1"]-b["x1"])<=6 and abs(a["y2"]-b["y2"])<=8
for w in windows():
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"]); T=pair_table(w,kind)
        if not T: continue
        C["n"]+=1
        top=kind==2; P={k:pxw(w[k],w) for k in ("open","close")}; s=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); sg=1 if top else -1
        for maxcb in (0,1,2,4):
            byj={}
            for t in sorted(T,key=lambda t:t["i"]):
                if t["cb"]<=maxcb and t["j"] not in byj: byj[t["j"]]=t
            R=list(byj.values())
            if not R: continue
            for nm,key in (("score",lambda t:t["score"]),("touches",lambda t:(t["t"],-t["ca"])),("latest j",lambda t:t["j"]),("longest",lambda t:-t["i"])):
                b=max(R,key=key); C[(maxcb,nm)]+=same(b,st)
        b=max(T,key=lambda t:t["score"]); C["base score"]+=same(b,st)
n=C.pop("n"); print("n",n)
for k,v in sorted(C.items(),key=lambda kv:-kv[1]): print(k,"%.3f"%(v/n))

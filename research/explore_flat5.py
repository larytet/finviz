import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, X, order, gaps_for
C=collections.Counter()
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; h=U/2
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    for kind in (2,3):
        f=[p for p in w["patterns"] if p["kind"]==kind]
        if not f: continue
        st=max(f,key=lambda p:p["strength"])
        if st["y1"]!=st["y2"]: continue
        top=kind==2; sg=1 if top else -1; bp=np.maximum(o,c) if top else np.minimum(o,c); by=(M-bp)/pp
        ords=[order(by,k,top) for k in range(200)]
        cands=[]
        for i in range(200):
            if min(ords[i])<10: continue
            for lv in {math.floor(bp[i]/h),math.ceil(bp[i]/h)}:
                y=(M-lv*h)/pp; g=sg*(by-y)
                if sg*(c[-1]-(M-y*pp))>0 and False: pass
                t=len(gaps_for(g,i,tol=9)); cb=int((g[i+1:]<-3).sum())
                last=gaps_for(g,i,tol=9)[-1] if t else i
                cands.append(dict(i=i,y=int(math.floor(y+1e-9)),t=t,cb=cb,L=600-X[i],last=last,d=abs(by[i]-y)))
        C["n"]+=1
        hit=lambda d: abs(X[d["i"]]-st["x1"])<=6 and abs(d["y"]-st["y1"])<=2
        C["present"]+=any(hit(d) for d in cands)
        for nm,key in (("max touches",lambda d:(d["t"],-d["cb"])),("min crossings",lambda d:(-d["cb"],d["t"])),("touch-cross",lambda d:d["t"]-0.5*math.log1p(d["cb"])),
                       ("longest clean",lambda d:(d["cb"]<=2,d["L"])),("latest touch",lambda d:(d["last"],d["t"])),("nearest anchor",lambda d:(d["t"]>=2,-d["d"]))):
            b=max(cands,key=key) if cands else None; C[nm]+=bool(b) and hit(b)
print(dict(C))

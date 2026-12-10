import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, X, order
C=collections.Counter(); starts=[]
def isround(v,step): return abs(v/step-round(v/step))<1e-6
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=np.array(w["open"],float),np.array(w["close"],float)
    for p in w["patterns"]:
        if p["kind"] not in (1,2,3) or p["y1"]!=p["y2"]: continue
        k="k1" if p["kind"]==1 else "flat"
        # level price interval consistent with floor(y)=y1
        lo,hi=M-(p["y1"]+1)*pp, M-p["y1"]*pp
        C[(k,"n")]+=1
        def anyround(step):
            a=math.ceil(lo/step-1e-9); return a*step<=hi+1e-9
        for nm,st in (("U/2",U/2),("U",U),("U/4",U/4),("int",1.0),("half",0.5),("5",5.0),("10",10.0),("dec",10**math.floor(math.log10(c[-1]))),("dec/2",10**math.floor(math.log10(c[-1]))/2),("dec/10",10**math.floor(math.log10(c[-1]))/10)):
            C[(k,nm)]+=anyround(st)
            # chance: fraction of pixel rows containing such a multiple = min(1, pp/st)
            C[(k,nm,"chance")]+=min(1,pp/st)
        if k=="flat":
            top=p["kind"]==2; b=np.minimum(o,c) if not top else np.maximum(o,c)  # price body: resistance uses max price
            lvl=(lo+hi)/2; i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            near=np.flatnonzero(np.abs(b-lvl)<=9*pp)
            starts.append((i, near[0] if len(near) else -1, near[near>=i][0] if (near>=i).any() else -1, len(near)))
for k in ("k1","flat"):
    n=C[(k,"n")]; print(k,"n",n)
    for nm in ("U/4","U/2","U","int","half","5","10","dec/10","dec/2","dec"):
        print(f"   multiple of {nm:6s}: {C[(k,nm)]/n:.3f}   chance {C[(k,nm,'chance')]/n:.3f}")
S=np.array(starts); print("flat lines: start bar = first touch in window", np.mean(S[:,0]==S[:,1]), " start = a touch", np.mean(S[:,0]==S[:,2]), " touches median",np.median(S[:,3]))

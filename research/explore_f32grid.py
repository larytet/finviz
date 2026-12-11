import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, half_grid_index
f=np.float32; C=collections.Counter()
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    for q in w["patterns"]:
        if q["kind"]==1 or (q["kind"] in (2,3) and q["y1"]==q["y2"]):
            tag="k1" if q["kind"]==1 else "flat"
            lev=half_grid_index(M-(q["y1"]+0.5)*pp,U)
            r64=math.floor((M-lev*U/2)/pp+1e-9); r64n=math.floor((M-lev*U/2)*300/(M-m))
            price32=f(lev)*f(U/2) ; r32=int(np.floor((f(M)-f(lev*U/2))*f(300)/(f(M)-f(m)))); r32b=int(np.floor((f(M)-price32)*f(300)/(f(M)-f(m))))
            C[tag,"n"]+=1; C[tag,"64 eps"]+=r64==q["y1"]; C[tag,"64 no eps"]+=r64n==q["y1"]; C[tag,"32 price f32(level)"]+=r32==q["y1"]; C[tag,"32 lev*f32(U/2)"]+=r32b==q["y1"]
            C[tag,"any"]+= q["y1"] in (r64,r64n,r32,r32b)
for k in sorted(C): print(k,C[k])

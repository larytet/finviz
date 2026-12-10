import numpy as np, math, collections
from hz_common import windows
from rules import nice_unit, order, half_grid_index
C=collections.Counter(); n=0
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    n+=1
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; h=U/2
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    sw=[]
    for j in range(200):
        for v,s in ((bt[j],-bt),(bb[j],bb)):
            L,R=order(s,j,True); sw.append((half_grid_index(v,U),L,R,j))
    true=k1[0]["y1"]
    def pick(score):
        D=collections.defaultdict(float)
        for k,L,R,j in sw:
            sc=score(L,R,j)
            if sc: D[k]+=sc
        if not D: return None
        k=max(D,key=lambda k:(D[k],-abs(k*h-c[-1]))); return math.floor((M-k*h)/pp+1e-9)
    V={"min>=15":lambda L,R,j:1.0*(min(L,R)>=15),
       "min>=15 (R to end ok)":lambda L,R,j:1.0*(min(L,R)>=15 or (L>=15 and j+R==199)),
       "min>=15, L to start ok":lambda L,R,j:1.0*(min(L,R)>=15 or (R>=15 and L==j)),
       "both edge ok":lambda L,R,j:1.0*(min(L,R)>=15 or (L>=15 and j+R==199) or (R>=15 and L==j)),
       "log min":lambda L,R,j:math.log1p(min(L,R))*(min(L,R)>=5),
       "min>=15 weighted":lambda L,R,j:min(L,R)/15*(min(L,R)>=15),
       "sqrt min >=10":lambda L,R,j:math.sqrt(min(L,R))*(min(L,R)>=10),
       "L+R>=40":lambda L,R,j:1.0*(L+R>=40 and min(L,R)>=5),
       "recent half x2":lambda L,R,j:(1+(j>=100))*(min(L,R)>=15)}
    for nm,f in V.items(): C[nm]+=pick(f)==true
for k,v in sorted(C.items(),key=lambda kv:-kv[1]): print(f"{k:26s} {v/n:.3f}")

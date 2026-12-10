import numpy as np, collections, math, itertools
from hz_common import windows, X, pxw
from rules import nice_unit, half_grid_index, order, gaps_for
CP=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
R=collections.Counter(); n=0
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    n+=1; M=w["patternsMaxRange"]; pp=(M-w["patternsMinRange"])/300; U=nice_unit(max(w["high"]),min(w["low"])); tgt=k1[0]["y1"]
    o,c=np.array(w["open"]),np.array(w["close"]); bt,bb=np.maximum(o,c),np.minimum(o,c)
    Po,Pc=pxw(w["open"],w),pxw(w["close"],w); top=np.minimum(Po,Pc); bot=np.maximum(Po,Pc)
    for K in (5,10,15):
        sw=[(k,half_grid_index(bt[k],U),"t") for k in range(200) if min(order(-bt,k,True))>=K]+[(k,half_grid_index(bb[k],U),"b") for k in range(200) if min(order(bb,k,True))>=K]
        cands={}
        for (a,la,ta),(b,lb,tb) in itertools.combinations(sorted(sw),2):
            if la!=lb: continue
            for mode in ("same","any"):
                if mode=="same" and ta!=tb: continue
                y=(M-la*U/2)/pp; ysrc=top if ta=="t" else bot; sg=1 if ta=="t" else -1
                g=sg*(ysrc-y); i=min(a,b); reps=gaps_for(g,i)
                if len(reps)<2: continue
                e=[max(g[x:z+1].max(),0) for x,z in zip(reps[:-1],reps[1:])]
                s=CP@np.r_[1,len(reps),np.log(np.diff(X[np.array(reps)])).sum(),np.log1p(e).sum(),np.log(600-X[i]),0]
                key=(mode,la); cands[key]=max(cands.get(key,-99),s)
        for mode in ("same","any"):
            C={k[1]:v for k,v in cands.items() if k[0]==mode}
            if not C: continue
            best=max(C,key=C.get); R[(K,mode)]+=math.floor((M-best*U/2)/pp+1e-9)==tgt
for k,v in sorted(R.items(),key=lambda t:-t[1]): print(f"  swings order>={k[0]} pair types {k[1]}: {v/n:.3f}")

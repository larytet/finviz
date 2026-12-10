import numpy as np, collections, itertools
from hz_common import windows, X, pxw
from rules import nice_unit, half_grid_index, order
W=[]
for w in windows():
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; U=nice_unit(max(w["high"]),min(w["low"]))
    o,c=np.array(w["open"],float),np.array(w["close"],float); bt,bb=np.maximum(o,c),np.minimum(o,c)
    ot=[order(-bt,k,True) for k in range(200)]; ob=[order(bb,k,True) for k in range(200)]
    tgt=K1[0]["y1"]; lv=lambda k,M=M,U=U,pp=pp:int(np.floor((M-k*U/2)/pp+1e-9))
    W.append((bt,bb,ot,ob,U,c[-1],tgt,lv))
print(len(W))
R=collections.Counter()
for bt,bb,ot,ob,U,cl,tgt,lv in W:
    for K in (5,10,15,20,30):
        cnt=collections.Counter()
        for k in range(200):
            if min(ot[k])>=K: cnt[half_grid_index(bt[k],U)]+=1
            if min(ob[k])>=K: cnt[half_grid_index(bb[k],U)]+=1
        if not cnt: continue
        kc=cl/(U/2)
        for N in (1,2,3,4):
            C=[k for k,v in cnt.items() if v>=N]
            if not C: continue
            for side in ("any","above","below"):
                CC=[k for k in C if side=="any" or (side=="above" and k>=kc) or (side=="below" and k<=kc)]
                if not CC: continue
                b=min(CC,key=lambda k:abs(k-kc)); R[(K,N,side,"nearest")]+=lv(b)==tgt
        b=max(cnt,key=lambda k:(cnt[k],-abs(k-kc))); R[(K,0,"-","most swings")]+=lv(b)==tgt
for k,v in sorted(R.items(),key=lambda t:-t[1])[:12]: print(f"  K {k[0]:2d} N>={k[1]} {k[2]:5s} {k[3]:12s} {v/len(W):.3f}")

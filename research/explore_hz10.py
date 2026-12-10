"""Kind 1 = the unit/2 level whose rounding band (+-unit/4) collects the most swing points? Several swing definitions."""
import collections, numpy as np, math
from hz_common import windows, pxw
from rules import order
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
R=collections.Counter(); ranks=collections.defaultdict(list); n=0
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,h,l,c=(np.array(w[k],float) for k in ("open","high","low","close")); bt,bb=np.maximum(o,c),np.minimum(o,c)
    kk=round((M-(k1[0]["y1"]+0.5)*pp)/(U/2))
    if math.floor((M-kk*U/2)/pp+1e-9)!=k1[0]["y1"]: continue
    n+=1
    lv_all=np.arange(math.ceil(m/(U/2)-1e-9), math.floor(M/(U/2)+1e-9)+1)
    ordt=[order(-bt,j,True) for j in range(200)]; ordb=[order(bb,j,True) for j in range(200)]   # body top max / body bottom min (price space)
    for kmin in (1,2,3,5,10):
        for series in ("body","hl","close"):
            if series=="body": tops=[bt[j] for j in range(200) if min(ordt[j])>=kmin]; bots=[bb[j] for j in range(200) if min(ordb[j])>=kmin]
            elif series=="hl":
                ot=[order(-h,j,True) for j in range(200)]; ob=[order(l,j,True) for j in range(200)]
                tops=[h[j] for j in range(200) if min(ot[j])>=kmin]; bots=[l[j] for j in range(200) if min(ob[j])>=kmin]
            else:
                ot=[order(-c,j,True) for j in range(200)]; ob=[order(c,j,True) for j in range(200)]
                tops=[c[j] for j in range(200) if min(ot[j])>=kmin]; bots=[c[j] for j in range(200) if min(ob[j])>=kmin]
            cnt=collections.Counter(round(v/(U/2)) for v in tops+bots)
            sc=np.array([cnt.get(k,0) for k in lv_all],float)
            if sc.max()==0: continue
            best=lv_all[sc==sc.max()]
            R[(series,kmin,"top1 (unique)")]+= len(best)==1 and best[0]==kk
            R[(series,kmin,"in tied top")]+= kk in best
            ranks[(series,kmin)].append(int(np.sum(sc>cnt.get(kk,0))))
print("kind 1 on grid:", n)
for key in sorted({k[:2] for k in R}, key=lambda t:-R[(t[0],t[1],"in tied top")]):
    r=np.array(ranks[key]); print(f"  {key[0]:5s} swing>={key[1]:2d}: top-1 unique {R[(key[0],key[1],'top1 (unique)')]/n:.3f}  in tied top {R[(key[0],key[1],'in tied top')]/n:.3f}  rank<=1 {np.mean(r<=1):.2f}")

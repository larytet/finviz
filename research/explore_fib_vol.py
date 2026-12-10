"""(1) Fibonacci: is the kind 1 level (or flat line) closer to a Fib retracement of the window swing than other half-gridline candidates?
(2) Volume spikes: are line anchors / second points / kind 1 swing bars high-volume days, compared with other major swings of similar order?"""
import collections, numpy as np, math
from hz_common import windows, pxw, X
from rules import nice_unit, half_grid_index, order, kind1_level
FIB=(0.0,0.236,0.382,0.5,0.618,0.786,1.0)
R=collections.Counter(); ranks=collections.defaultdict(list); volz=collections.defaultdict(list)
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,h,l,c,v=(np.array(w[k],float) for k in ("open","high","low","close","volume"))
    rv=v/np.median(v)                                       # relative volume
    lv_all=np.arange(math.ceil(m/(U/2)-1e-9), math.floor(M/(U/2)+1e-9)+1)*(U/2)
    k1=[p for p in w["patterns"] if p["kind"]==1]
    # Fibonacci on several swing definitions
    swings={"hi/lo":(h.max(),l.min(),int(np.argmax(h)),int(np.argmin(l))),"close":(c.max(),c.min(),int(np.argmax(c)),int(np.argmin(c)))}
    for p in [q for q in w["patterns"] if q["kind"]==1 or (q["kind"] in (2,3) and q["y1"]==q["y2"])]:
        lev=M-(p["y1"]+0.5)*pp; grp="kind1" if p["kind"]==1 else "flat"
        for sn,(H,L,ih,il) in swings.items():
            fibs=[L+f*(H-L) for f in FIB[1:-1]]
            dist=lambda x: min(abs(x-f) for f in fibs)
            d_true=dist(lev); d_all=np.array([dist(x) for x in lv_all])
            ranks[(grp,sn)].append(np.mean(d_all<d_true-1e-9))    # share of candidates closer to a Fib level (0 = closest)
            R[(grp,sn,"closest grid level to a Fib")]+= np.all(d_all>=d_true-1e-9); R[(grp,sn,"n")]+=1
    # volume at anchors and second points of anchored sloped lines vs other major swings
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
        s=pxw(np.maximum(o,c) if top else np.minimum(o,c),w); oi=min(order(s,i,top))
        others=[j for j in range(200) if j!=i and abs(min(order(s,j,top))-oi)<=max(3,oi*0.3)]
        if others: volz["anchor"].append(np.mean(rv[others]<rv[i]))
    if k1:
        kk=half_grid_index(M-(k1[0]["y1"]+0.5)*pp,U); bt,bb=np.maximum(o,c),np.minimum(o,c)
        sw=[j for j in range(200) if (min(order(-bt,j,True))>=15 and half_grid_index(bt[j],U)==kk) or (min(order(bb,j,True))>=15 and half_grid_index(bb[j],U)==kk)]
        oth=[j for j in range(200) if (min(order(-bt,j,True))>=15 or min(order(bb,j,True))>=15) and j not in sw]
        for j in sw:
            if oth: volz["kind1 level swings"].append(np.mean(rv[oth]<rv[j]))
for grp in ("kind1","flat"):
    for sn in ("hi/lo","close"):
        n=R[(grp,sn,"n")]; r=np.array(ranks[(grp,sn)])
        print(f"Fib {grp:5s} swing={sn:5s}: level is the grid candidate closest to a Fib retracement {R[(grp,sn,'closest grid level to a Fib')]/n:.3f}; mean share of candidates closer {r.mean():.3f} (random ~0.5)")
for k,vv in volz.items(): print(f"volume percentile of {k:20s} among comparable major swings: mean {np.mean(vv):.3f} (random 0.5), share in top 20%: {np.mean(np.array(vv)>=0.8):.3f} (random 0.2), n={len(vv)}")

import json, glob, numpy as np, collections
from hz_common import B
from rules import nice_unit, half_grid_index, order
R=collections.Counter(); n=0
for p in sorted(glob.glob(B+"/new_2026-12-10/daily_*_b1000.json")):
    f=json.load(open(p))
    if "_error" in f or len(f["close"])<600: continue
    K1=[q for q in f["patterns"] if q["kind"]==1]
    if not K1: continue
    n+=1; tgt=K1[0]["y1"]
    h,l=np.array(f["high"][-200:]),np.array(f["low"][-200:]); U=nice_unit(h.max(),l.min())
    M,m=f["patternsMaxRange"],f["patternsMinRange"]
    if len(f["close"])>200:
        from rules import nice_unit as nu
    # recompute pixel mapping for the 200-bar window (patterns refer to last 200 bars)
    import finviz_patterns as fp
    lo,hi=fp.nice_range(h.max(),l.min()); pp=(hi-lo)/300
    o,c=np.array(f["open"]),np.array(f["close"]); bt,bb=np.maximum(o,c),np.minimum(o,c)
    for H in (200,300,400,600):
        st=len(c)-H; t,b_=bt[st:],bb[st:]
        for K in (10,15,25):
            cnt=collections.Counter()
            for k in range(H):
                if min(order(-t,k,True))>=K: cnt[half_grid_index(t[k],U)]+=1
                if min(order(b_,k,True))>=K: cnt[half_grid_index(b_[k],U)]+=1
            cand={k:v for k,v in cnt.items() if lo<=k*U/2<=hi}
            if not cand: continue
            best=max(cand,key=lambda k:(cand[k],-abs(k*U/2-c[-1])))
            R[(H,K)]+=int(np.floor((hi-best*U/2)/pp+1e-9))==tgt
print("windows",n)
for k,v in sorted(R.items()): print(f"  history {k[0]} bars, K {k[1]}: {v}/{n}")

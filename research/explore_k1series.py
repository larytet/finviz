import numpy as np, collections
from hz_common import windows
from rules import nice_unit, half_grid_index, order
R=collections.Counter(); n=0
for w in windows():
    K1=[p for p in w["patterns"] if p["kind"]==1]
    if not K1: continue
    n+=1; M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300; U=nice_unit(max(w["high"]),min(w["low"])); tgt=K1[0]["y1"]
    o,c,h,l=(np.array(w[k],float) for k in ("open","close","high","low"))
    S={"body":(np.maximum(o,c),np.minimum(o,c)),"hl":(h,l),"close":(c,c),"mixed body-top/low":(np.maximum(o,c),l)}
    for nm,(hi,lo) in S.items():
        oh=[order(-hi,k,True) for k in range(200)]; ol=[order(lo,k,True) for k in range(200)]
        for K in (10,15,20):
            for side in ("both","highs","lows"):
                cnt=collections.Counter()
                for k in range(200):
                    if side!="lows" and min(oh[k])>=K: cnt[half_grid_index(hi[k],U)]+=1
                    if side!="highs" and min(ol[k])>=K: cnt[half_grid_index(lo[k],U)]+=1
                if not cnt: continue
                b=max(cnt,key=lambda k:(cnt[k],-abs(k*U/2-c[-1])))
                R[(nm,K,side)]+=int(np.floor((M-b*U/2)/pp+1e-9))==tgt
for k,v in sorted(R.items(),key=lambda t:-t[1])[:10]: print(f"  {str(k):40s} {v/n:.3f}")

# Off-grid kind 1: which body in the winning cell gives the raw level
import os, sys, math, numpy as np, collections
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
from hz_common import windows
cnt=collections.Counter(); rows=[]
for w in windows():
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if not k1: continue
    y=k1[0]["y1"]; o,h,l,c=(np.array(w[k][-200:],float) for k in ("open","high","low","close"))
    lr,hr=w["patternsMinRange"],w["patternsMaxRange"]; U=fp.nice_unit(h.max(),l.min()); ppp=300/(hr-lr)
    if U*ppp/2<19: continue
    row=lambda p: math.floor((hr-p)*ppp+1e-9)
    gridrows={row(m*U/2) for m in range(-1,200) if lr-U<=m*U/2<=hr+U}
    tops,bots=np.maximum(o,c),np.minimum(o,c)
    sw=[]
    for k in range(200):
        for val,tp in ((tops[k],True),(bots[k],False)):
            e=min(fp.extremity(-tops if tp else bots,k,True))
            if e>=5: sw.append((k,val,tp,e))
    on=y in gridrows; cnt["on" if on else "off"]+=1
    # which swings (any order>=5) lie on row y exactly / within 1
    ex=[s for s in sw if abs(row(s[1])-y)<=1]
    if not on: rows.append((w.get("ticker"),y,[(s[0],round(s[1],3),"T" if s[2] else "B",s[3]) for s in ex], "bodies at row:",int(np.sum(np.abs(np.floor((hr-np.r_[tops,bots])*ppp)-y)<=1))))
    else:
        cnt["on_with_swing_within1"]+=bool(ex)
print(cnt)
for r in rows: print(r)

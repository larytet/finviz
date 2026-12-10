"""Snapping rule: a line becomes horizontal when its anchor and second point round to the same unit/2 level?
Sloped anchored lines with an identified second body point: share whose two points round to the same level (expect ~0 if the rule holds).
Also: their drawn price change |y2-y1| in half-steps, vs flat lines."""
import collections, numpy as np, math
from hz_common import windows, pxw, X
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
R=collections.Counter(); dys=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    P={k:pxw(w[k],w) for k in ("open","close")}; o,c=np.array(w["open"],float),np.array(w["close"],float)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); src=[k for k in ("open","close") if np.floor(P[k][i])==p["y1"]]
        if not src: continue
        top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]); bodyp=np.maximum(o,c) if top else np.minimum(o,c)
        y0=P[src[0]][i]; js=np.arange(i+2,200); y2p=y0+(body[js]-y0)*(600-X[i])/(X[js]-X[i]); cj=js[np.floor(y2p)==p["y2"]]
        if len(cj)!=1: continue
        j=int(cj[0]); a_price=(o if src[0]=="open" else c)[i]; b_price=bodyp[j]
        R["n"]+=1; same=round(a_price/(U/2))==round(b_price/(U/2)); R["same level"]+=same
        dys.append(abs(p["y2"]-p["y1"])*pp/(U/2))
print(f"sloped lines with identified 2nd point: {R['n']}; both points round to the same unit/2 level: {R['same level']} = {R['same level']/R['n']:.3f}")
d=np.array(dys); print("their drawn price change in half-steps quantiles 1/5/10/50:", np.percentile(d,[1,5,10,50]).round(2), " share < 1 half-step:", np.mean(d<1).round(3))

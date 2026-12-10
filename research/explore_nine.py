import numpy as np
from scipy.stats import spearmanr
from hz_common import windows
from rules import X, original_lines, line_from, pxw
rows=[]
for w in windows():
    Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    for q in w["patterns"]:
        if q["kind"]!=3 or q["bounces"]!=2: continue
        i=int(np.flatnonzero(np.floor(X)==q["x1"])[0])
        if i not in (21,22,23): continue
        ly=line_from(Ol[id(q)]); b=np.maximum(P["open"],P["close"]); g=-(b-ly); inner=-(np.minimum(P["open"],P["close"])-ly)
        if not (np.abs(g[184:189])<=1).any(): continue
        f=dict(S=q["strength"],e=g[i:187].max(),epos=i+int(np.argmax(g[i:187])),mean=g[i:].mean(),median=np.median(g[i:]),area_after=np.clip(g[187:],0,None).sum(),
               maxafter=g[187:].max(),y2=q["y2"],y1=q["y1"],slope=Ol[id(q)][2],close=-(P["close"][-1]-ly[-1]),lowwick=(-(P["low"]-ly))[i:].min(),
               inner_mean=inner[i:].mean(),bodysize=np.abs(P["open"]-P["close"])[i:].mean(),range_mean=np.abs(P["high"]-P["low"])[i:].mean(),
               pre_min=g[:i].min(),pre_mean=g[:i].mean(),U=(M-m),ticker=w["ticker"])
        rows.append(f)
rows.sort(key=lambda r:r["S"])
keys=[k for k in rows[0] if k not in ("ticker",)]
for r in rows: print(r["ticker"].ljust(6)," ".join(f"{k}={r[k]:.1f}" for k in keys))
S=[r["S"] for r in rows]
print("n",len(rows))
for k in keys[1:]:
    rho=spearmanr(S,[r[k] for r in rows]).correlation; print(f"{k:12s} spearman {rho:+.2f}")

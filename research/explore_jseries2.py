import numpy as np, collections
from hz_common import windows
from rules import X, pxw, original_lines
C=collections.Counter(); N=0
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close","high","low")}; O=original_lines(w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        x0,y0,b=O[id(p)]; i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if min(abs(y0-P["open"][i]),abs(y0-P["close"][i]))>0.5+1e-9: continue
        ya=P["open"][i] if abs(y0-P["open"][i])<=abs(y0-P["close"][i]) else P["close"][i]
        top=p["kind"]==2
        S=dict(body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"]),
               inner=np.maximum(P["open"],P["close"]) if top else np.minimum(P["open"],P["close"]),
               wick=P["high"] if top else P["low"], mid=(P["open"]+P["close"])/2, hlc3=(P["high"]+P["low"]+P["close"])/3)
        y2o=y0+b*(600-x0); js=np.arange(i+2,200)
        hits={k:int((np.abs(ya+(s[js]-ya)*(600-X[i])/(X[js]-X[i])-y2o)<=0.75).sum()) for k,s in S.items()}
        rank=sorted([q["strength"] for q in w["patterns"] if q["kind"]==p["kind"]],reverse=True).index(p["strength"])
        C[("rank",rank,hits["body"]>=1)]+=1
        C[("bounces",min(p["bounces"],5),hits["body"]>=1)]+=1
        C[("inpattern",any(4<=q["kind"]<=11 for q in w["patterns"]),hits["body"]>=1)]+=1
        if hits["body"]>=1: continue
        N+=1
        for k,v in hits.items(): C[k]+=v>=1
        # chance: density of hits for a random offset
        C["rand_body"]+=int((np.abs(ya+(S["body"][js]-ya)*(600-X[i])/(X[js]-X[i])-(y2o+20))<=0.75).sum())>=1
print("anchored lines with no body j:",N, dict(C))

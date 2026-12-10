import numpy as np
from hz_common import windows
from rules import X, pxw, original_lines
A=[];B=[];S=[]
for w in windows():
    P={k:pxw(w[k],w) for k in ("open","close")}; O=original_lines(w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        x0,y0,b=O[id(p)]; i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if min(abs(y0-P["open"][i]),abs(y0-P["close"][i]))>0.5+1e-9: continue
        ya=P["open"][i] if abs(y0-P["open"][i])<=abs(y0-P["close"][i]) else P["close"][i]
        top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        y2o=y0+b*(600-x0); js=np.arange(i+2,200); pred=ya+(body[js]-ya)*(600-X[i])/(X[js]-X[i])
        d=pred-y2o
        if (np.abs(d)<=0.75).any(): continue
        A.append(np.abs(d).min()); B.append(np.abs(pred-y2o-15).min())
        # slope-space distance: px at bar j
        S.append(np.min(np.abs(d)*(X[js]-X[i])/(600-X[i])))
A,B,S=map(np.array,(A,B,S))
for t in (1,1.5,2,3,5): print(f"min |dy2| <= {t}: {np.mean(A<=t):.2f}  random offset {np.mean(B<=t):.2f}")
print("dist at j (px) pct", np.round(np.percentile(S,[10,25,50,75,90]),2))

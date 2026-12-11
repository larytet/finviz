import numpy as np, collections
from hz_common import windows
from rules import X, pxw, original_lines
C=collections.Counter()
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; pp=(M-m)/300
    P={k:pxw(w[k],w) for k in ("open","close")}; O=original_lines(w)
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        x0,y0,b=O[id(p)]; i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if min(abs(y0-P["open"][i]),abs(y0-P["close"][i]))>0.5+1e-9: continue
        C["anchored"]+=1
        ya=P["open"][i] if abs(y0-P["open"][i])<=abs(y0-P["close"][i]) else P["close"][i]
        top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        y2o=y0+b*(600-x0); js=np.arange(i+2,200)
        lin=ya+(body[js]-ya)*(600-X[i])/(X[js]-X[i])
        pa=M-ya*pp; pj=M-body[js]*pp
        lg=(M-np.exp(np.log(pa)+(np.log(pj)-np.log(pa))*(600-X[i])/(X[js]-X[i])))/pp
        nl=(np.abs(lin-y2o)<=0.75).sum(); ng=(np.abs(lg-y2o)<=0.75).sum()
        C["lin_unique"]+=nl==1; C["log_unique"]+=ng==1; C["lin_any"]+=nl>=1; C["log_any"]+=ng>=1
print(C)

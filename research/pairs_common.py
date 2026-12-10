"""Identify (anchor i, second point j) of Finviz sloped lines: anchor = start bar open/close (floor match), j = unique later body bar
consistent with floor(y2). Uses original (de-averaged) channel lines."""
import numpy as np
from rules import X, pxw, original_lines
def identified_pairs(w):
    P={k:pxw(w[k],w) for k in ("open","close")}; O=original_lines(w); out=[]
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        x0,y0,b=O[id(p)]; i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
        if min(abs(y0-P["open"][i]),abs(y0-P["close"][i]))>0.5+1e-9: continue
        a_src="open" if abs(y0-P["open"][i])<=abs(y0-P["close"][i]) else "close"; ya=P[a_src][i]
        top=p["kind"]==2; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        y2o=y0+b*(600-x0)
        js=np.arange(i+2,200); pred=ya+(body[js]-ya)*(600-X[i])/(X[js]-X[i])
        cj=js[np.abs(pred-y2o)<=0.75]
        if len(cj)!=1: continue
        out.append(dict(p=p,i=i,j=int(cj[0]),top=top,body=body,a_src=a_src,ya=ya))
    return out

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

def identified_pairs_px(w, include_channels=False):
    """Exp 161: lines pass through integer pixel points (floor X, floor body y) of anchor i and second point j, extrapolated to x=600 and floored.
    Returns dicts(p, i, j, top, body, n_j) with j the most extreme of the consistent bars (n_j = number consistent)."""
    from rules import order
    P={k:pxw(w[k],w) for k in ("open","close")}; out=[]
    for p in w["patterns"]:
        if p["kind"] not in (2,3) or p["y1"]==p["y2"]: continue
        if not include_channels and any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(p["x1"],p["y1"]) or (q["x3"],q["y3"])==(p["x1"],p["y1"])) for q in w["patterns"]): continue
        i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); top=p["kind"]==2
        body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        if np.floor(body[i])!=p["y1"]: continue
        js=np.arange(i+2,200); xi,xj=np.floor(X[i]),np.floor(X[js])
        pred=p["y1"]+(np.floor(body[js])-p["y1"])*(600-xi)/(xj-xi)
        cj=js[np.floor(pred+1e-9)==p["y2"]]
        if not len(cj): continue
        j=int(max(cj,key=lambda k:min(order(body,k,top))))
        out.append(dict(p=p,i=i,j=j,top=top,body=body,n_j=len(cj)))
    return out

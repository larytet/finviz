"""Flat-line candidates: half-gridline levels with >= 2 major body swings rounding to them; start = first major swing whose open or close
rounds to the level (exp. 96)."""
import numpy as np, math
from rules import X, pxw, order, gaps_for, nice_unit, half_grid_index, same
def flat_candidates(w, kind, minA=5, min_sw=2, max_cross=6, tol=3):
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    o,c=pxw(w["open"],w),pxw(w["close"],w); top=kind==2; s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    oprice,cprice=np.array(w["open"],float),np.array(w["close"],float); price=M-s*pp
    ords=[order(s,j,top) for j in range(200)]
    D={}
    for j in range(200):
        if min(ords[j])>=minA:
            for k in {half_grid_index(oprice[j],U),half_grid_index(cprice[j],U),half_grid_index(price[j],U)}: D.setdefault(k,[]).append(j)
    out=[]
    for k,js in D.items():
        js=sorted(set(js))
        if len(js)<min_sw: continue
        y=(M-k*U/2)/pp; i=js[0]; g=sg*(s-y)
        if (g[i:]<-tol).sum()>max_cross: continue
        out.append(dict(x1=int(np.floor(X[i])), y2=y, n=len(gaps_for(g,i)), nsw=len(js), L=600-X[i], i=i))
    return out

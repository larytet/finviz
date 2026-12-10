import math, sys, numpy as np
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for
rows=[]
for w in windows():
    if "volume" not in w: continue
    V=np.array(w["volume"],float); V=np.where(V>0,V,np.nan)
    if np.isnan(V).mean()>0.1: continue
    P={k:(w["patternsMaxRange"]-np.array(w[k],float))*300/(w["patternsMaxRange"]-w["patternsMinRange"]) for k in ("open","close")}
    Ol=original_lines(w)
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        top=q["kind"]==2; sg=1 if top else -1; body=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(body-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); reps=gaps_for(g,i,tol=9)
        if len(reps)<2: continue
        d=np.diff(X[np.array(reps)]); e=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]
        c=fp.STRENGTH_COEF; L=600-X[i]
        pred=c[0]+c[1]*len(reps)+c[2]*np.log(d).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(L)+c[5]*abs(Ol[id(q)][2])
        mv=np.nanmean(V); mvl=np.nanmean(V[i:]); rv=V[np.array(reps)]
        rows.append(dict(res=math.log(q["strength"])-pred,
            s_rel=np.nansum(np.log(rv/mv)), m_rel=np.nanmean(np.log(rv/mv)), s_rel_line=np.nansum(np.log(rv/mvl)),
            log_mv=math.log(mv), log_last=math.log(V[-1]/mv) if V[-1]==V[-1] else 0, s_vol_line=math.log(np.nansum(V[i:])/np.nansum(V)),
            anchor_rel=math.log(V[i]/mv) if V[i]==V[i] else 0))
r=np.array([x["res"] for x in rows]); print("lines",len(rows),"resid std %.3f"%r.std())
for k in rows[0]:
    if k=="res": continue
    v=np.array([x[k] for x in rows],float); ok=np.isfinite(v); print(f"{k:12s} corr {np.corrcoef(v[ok],r[ok])[0,1]:+.3f}")

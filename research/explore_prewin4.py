import json, glob, os, math, sys, numpy as np
sys.path.insert(0,".."); import finviz_patterns as fp
from rules import X, original_lines, line_from, gaps_for
D=os.path.expanduser("~/fvr/finviz_samples"); rows=[]
Xs=np.arange(-800,200)*600/199
for p in sorted(glob.glob(f"{D}/**/*_b1000.json",recursive=True)):
    full=json.load(open(p)); n=len(full["close"])
    if n<400 or not full.get("patterns"): continue
    w={k:full[k][-200:] for k in ("open","close","high","low")}; w.update(patterns=full["patterns"],patternsMaxRange=full["patternsMaxRange"],patternsMinRange=full["patternsMinRange"])
    pp=300/(w["patternsMaxRange"]-w["patternsMinRange"])
    O=(w["patternsMaxRange"]-np.array(full["open"]))*pp; C=(w["patternsMaxRange"]-np.array(full["close"]))*pp  # full history in window px
    Ol=original_lines(w)
    for q in w["patterns"]:
        if q["kind"] not in (2,3): continue
        top=q["kind"]==2; sg=1 if top else -1; body=np.minimum(O,C) if top else np.maximum(O,C)
        xs=Xs[-n:]; ly=line_from(Ol[id(q)],xs); g=sg*(body-ly)
        i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); ia=n-200+i
        gw=g[n-200:]; reps=gaps_for(gw,i,tol=9)
        if len(reps)<2: continue
        L=600-X[i]; d=np.diff(X[np.array(reps)]); e=[max(gw[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]
        c=fp.STRENGTH_COEF; sl=abs(Ol[id(q)][2])
        pred=c[0]+c[1]*len(reps)+c[2]*np.log(d).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(L)+c[5]*sl
        back=g[:ia][::-1]; cr=np.flatnonzero(back<-3); clean=cr[0] if len(cr) else len(back)
        seg=back[:clean]; tch=np.flatnonzero(seg<=9); pre_t=(1+int((np.diff(tch)>8).sum())) if len(tch) else 0
        rows.append(dict(res=math.log(q["strength"])-pred, clean=min(clean,300), pre_t=pre_t, cr50=int((back[:50]<-3).sum()), tick=os.path.basename(p)))
r=np.array([x["res"] for x in rows]); print("lines",len(rows))
for k in ("clean","pre_t","cr50"):
    v=np.array([x[k] for x in rows],float); print(k, "corr with residual %.3f"%np.corrcoef(v,r)[0,1], "log1p corr %.3f"%np.corrcoef(np.log1p(v),r)[0,1])

import math, sys, numpy as np
sys.path.insert(0,"..")
import finviz_patterns as fp
from hz_common import windows
from pairs_common import identified_pairs
from rules import X, original_lines, line_from, gaps_for, order
rows=[]
for w in windows():
    Ol=original_lines(w)
    for d in identified_pairs(w):
        q=d["p"]; top=d["top"]; sg=1 if top else -1; body=d["body"]; i,j=d["i"],d["j"]
        g=sg*(body-line_from(Ol[id(q)])); reps=gaps_for(g,i,tol=9)
        if len(reps)<2: continue
        dd=np.diff(X[np.array(reps)]); e=[max(g[a:b+1].max(),0) for a,b in zip(reps[:-1],reps[1:])]
        c=fp.STRENGTH_COEF; L=600-X[i]
        pred=c[0]+c[1]*len(reps)+c[2]*np.log(dd).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(L)+c[5]*abs(Ol[id(q)][2])
        oi=order(body,i,top); oj=order(body,j,top)
        rows.append(dict(res=math.log(q["strength"])-pred, oi_l=math.log1p(oi[0]), oi_r=math.log1p(oi[1]), oj_l=math.log1p(oj[0]), oj_r=math.log1p(oj[1]),
            cb=math.log1p(int((g[i+1:j]<-3).sum())), ca=math.log1p(int((g[j+1:]<-3).sum())), jpos=(199-j)/60, ji=(j-i)/200,
            j_is_touch=float(j in reps), mind=float(np.min(np.abs(g[reps]))), sumabs=float(np.sum(np.abs(g[reps])))))
r=np.array([x["res"] for x in rows]); print("lines",len(rows))
keys=[k for k in rows[0] if k!="res"]
for k in keys:
    v=np.array([x[k] for x in rows]); print(f"{k:10s} corr {np.corrcoef(v,r)[0,1]:+.3f}")
F=np.column_stack([np.ones(len(r))]+[np.array([x[k] for x in rows]) for k in keys]); b=np.linalg.lstsq(F,r,rcond=None)[0]
print("residual R2 from all %.3f"%(1-(r-F@b).var()/r.var()))

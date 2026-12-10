import numpy as np, math, sys, os
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp
import hz_common
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from pairs_common import identified_pairs_px
hz_common.SETS=["1","2","3","4"]; R=[]
for w in windows():
    Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close")}; v=np.abs(np.diff(P["close"])).mean()
    for dd in identified_pairs_px(w):
        q=dd["p"]; J=dd["j"]
        top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); L=math.log(600-X[i]); sl=abs(Ol[id(q)][2])
        row=[math.log(q["strength"])]
        for reps in (gaps_for(g,i,tol=10,gap=3), fp._bounce_bars(g,i,J)):
            if len(reps)<2: row=None; break
            ra=np.array(reps); d=np.diff(X[ra]); e=np.array([max(g[a:c+1].max(),0) for a,c in zip(reps[:-1],reps[1:])])/v; t=max(g[reps[-1]:].max(),0)/v
            row+= [len(reps),np.log(d).sum(),np.log1p(e).sum(),L,sl,math.log1p(t)]
        if row: R.append(row)
R=np.array(R); y=R[:,0]
for nm,cols in (("clusters",slice(1,7)),("pivots",slice(7,13))):
    A=np.c_[np.ones(len(y)),R[:,cols]]; c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c
    print(nm,"n",len(y),"R2 %.4f"%(1-r.var()/y.var()),np.round(c,3).tolist())

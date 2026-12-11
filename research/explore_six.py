import numpy as np, math, sys
sys.path.insert(0,".."); import finviz_patterns as fp
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for
c=fp.STRENGTH_COEF
for w in windows():
    if w["ticker"] not in ("SPY","IVV","IWM","GPIX","EEMV","QQQ","DIA","QQQE","HELO","IOO","SLYV","EWP","ECL","ACN"): continue
    Ol=original_lines(w); M,m=w["patternsMaxRange"],w["patternsMinRange"]
    P={k:(M-np.array(w[k],float))*300/(M-m) for k in ("open","close")}
    for q in w["patterns"]:
        if q["kind"] not in (2,3) or q["bounces"]!=2: continue
        top=q["kind"]==2; sg=1 if top else -1; b=np.minimum(P["open"],P["close"]) if top else np.maximum(P["open"],P["close"])
        g=sg*(b-line_from(Ol[id(q)])); i=int(np.flatnonzero(np.floor(X)==q["x1"])[0]); r=gaps_for(g,i,tol=10,gap=3)
        d=np.diff(X[np.array(r)]); e=[max(g[a:cc+1].max(),0) for a,cc in zip(r[:-1],r[1:])]
        pr=c[0]+c[1]*len(r)+c[2]*np.log(d).sum()+c[3]*np.log1p(e).sum()+c[4]*math.log(600-X[i])+c[5]*abs(Ol[id(q)][2])
        print(f"{w['ticker']:5s} k{q['kind']} S {q['strength']:8.1f} pred {math.exp(pr):8.1f} res {math.log(q['strength'])-pr:+.2f} touches {r} e {np.round(e,0).tolist()} slope {Ol[id(q)][2]:+.3f} L {600-X[i]:.0f} range {M-m:.2f} close {w['close'][-1]}")

"""Families of lines with identical (i, j) bars across windows (shared market dates): residual of the exp 195 formula vs candidate features, Spearman within families."""
import numpy as np, math, sys, collections
sys.path.insert(0,".."); import finviz_patterns as fp
from scipy.stats import spearmanr
from hz_common import windows
from rules import X, original_lines, line_from, gaps_for, pxw
from pairs_common import identified_pairs_px
c=fp.STRENGTH_COEF; fam=collections.defaultdict(list)
for w in windows():
    Ol=original_lines(w); P={k:pxw(w[k],w) for k in ("open","close","high","low")}
    v=np.abs(np.diff(P["close"])).mean(); V=np.array(w["volume"],float)
    for d in identified_pairs_px(w):
        q=d["p"]; sg=1 if d["top"] else -1; ly=line_from(Ol[id(q)]); g=sg*(d["body"]-ly); i,j=d["i"],d["j"]
        r=gaps_for(g,i,tol=10,gap=3)
        if len(r)<2: continue
        dd=np.diff(X[np.array(r)]); e=np.array([max(g[a:b+1].max(),0) for a,b in zip(r[:-1],r[1:])]); tail=max(g[r[-1]:].max(),0)
        pr=c[0]+c[1]*len(r)+c[2]*np.log(dd).sum()+c[3]*np.log1p(e/v).sum()+c[4]*math.log(600-X[i])+c[5]*abs(Ol[id(q)][2])+c[6]*math.log1p(tail/v)
        wick=sg*((P["high"] if d["top"] else P["low"])-ly)
        f=dict(res=math.log(q["strength"])-pr, status=q["status"], close=sg*(P["close"][-1]-ly[-1]), lowwick_min=wick[i:].min(),
               wick_cross=int((wick[i:]<-3).sum()), body_cross=int((g[i:]<-3).sum()), mean_gap=np.log1p(np.clip(g[i:],0,None).mean()/v),
               rng=math.log((P["low"]-P["high"]).mean()), vol_touch=math.log(V[np.array(r)].mean()/V.mean()+1e-3), n_bars_near=int((np.abs(g[i:])<=10).sum()),
               trend=sg*(P["close"][-1]-P["close"][i])/v, y2=q["y2"], y1=q["y1"], pre=np.clip(g[:i],0,None).mean()/v if i>0 else 0, i=i, len_tail=199-r[-1])
        fam[(i,j,q["kind"],len(r))].append(f)
F=[L for L in fam.values() if len(L)>=4]; print("families",len(F),"lines",sum(map(len,F)))
keys=[k for k in F[0][0] if k!="res"]
for k in keys:
    rs=[];wts=[]
    for L in F:
        a=[x[k] for x in L]; b=[x["res"] for x in L]
        if np.std(a)>0: rs.append(spearmanr(a,b).correlation); wts.append(len(L))
    rs=np.array(rs); print(f"{k:12s} mean within-family spearman {np.average(rs,weights=wts):+.3f} (families {len(rs)})")

"""Candidates = (major anchor pivot i, recent pivot j); measure recall and top-1 vs Finviz strongest line under simple rankings."""
import numpy as np, itertools, collections
from load import load_windows
from feats import X, px
from explore_zig import order
from select_eval import gaps_for
W = [w for w in load_windows() if w["patterns"]]
def cands(w, kind, minL_anchor, minR_anchor, recent, minL_second, max_cross):
    o,c=px(w["open"],w),px(w["close"],w); top=kind==2
    s=np.minimum(o,c) if top else np.maximum(o,c); sg=1 if top else -1
    ords=[order(s,j,top) for j in range(200)]
    A=[i for i in range(200) if ords[i][0]>=minL_anchor and ords[i][1]>=minR_anchor]
    J=[j for j in range(200-recent,200) if ords[j][0]>=minL_second]
    out=[]
    for i in A:
        for j in J:
            if j-i<3: continue
            a=(s[j]-s[i])/(X[j]-X[i]); ly=s[i]+a*(X-X[i]); g=sg*(s-ly)
            ncross=(g[i:]<-1).sum()
            if ncross>max_cross: continue
            reps=gaps_for(g,i)
            out.append(dict(i=i,j=j,x1=int(np.floor(X[i])),y2=s[i]+a*(600-X[i]),n=len(reps),L=600-X[i],oi=min(ords[i]),oj=ords[j][0],ncross=ncross,slope=abs(a)))
    return out
def same(cd,p): return abs(cd["x1"]-p["x1"])<=6 and abs(cd["y2"]-p["y2"])<=8
rankers={"n then L":lambda d:(d["n"],d["L"]),"L":lambda d:d["L"],"anchor order":lambda d:d["oi"],"n*L":lambda d:d["n"]*d["L"],
         "second order":lambda d:d["oj"],"few cross then n":lambda d:(-d["ncross"],d["n"],d["L"]),"flattest":lambda d:-d["slope"]}
for params in ((5,5,50,5,3),(10,10,50,10,3),(5,5,50,20,3),(10,5,40,20,2),(10,10,60,30,5),(20,10,50,20,3)):
    tot=rec=0; top=collections.Counter(); nc=[]
    for w in W:
        for kind in (2,3):
            L=[p for p in w["patterns"] if p["kind"]==kind]
            if not L: continue
            best=max(L,key=lambda p:p["strength"]); C=cands(w,kind,*params); tot+=1; nc.append(len(C))
            rec+=any(same(d,best) for d in C)
            for k,f in rankers.items():
                if C: top[k]+=same(max(C,key=f),best)
    print(f"params(anchorL,anchorR,recent,secondL,maxcross)={params}: cands median {np.median(nc):.0f} recall {rec/tot:.3f} top1: "+" ".join(f"{k}={v/tot:.3f}" for k,v in top.items()), flush=True)

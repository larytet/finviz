"""(a) kind 1 = grid level with the best line-style score (touch clusters of bodies, pooled strength formula), several tolerances;
(b) flat kind 2/3 lines: is x1 the first body touch (within tol) of the level, and do bounces match the cluster counter?"""
import collections, numpy as np, math
from hz_common import windows, pxw, X
from rules import gaps_for
def nice_unit(high, low):
    step=(high-low)/10; base=10.0**math.floor(math.log10(step)); m=math.ceil(step/base)
    m=10 if m>5 else 5 if m>2 else 2 if m>1 else m; return m*base
CO=np.array([10.709,-2.519,0.609,0.342,-0.650,-1.333])
def line_score(g,i0):
    reps=gaps_for(g,i0)
    if len(reps)<2: return len(reps), -1e9
    t=X[np.array(reps)]; dd=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]; L=600-X[reps[0]]
    return len(reps), CO@np.r_[1,len(reps),np.log(dd).sum(),np.sum(np.log(np.abs(np.array(segs))+1)),np.log(L),0]
A=collections.Counter(); B=collections.Counter(); nB=0; firsts=[]
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300
    levels=np.arange(math.ceil(m/(U/2)-1e-9), math.floor(M/(U/2)+1e-9)+1)*(U/2); Y=(M-levels)/pp; ly=np.floor(Y+1e-9)
    P={k:pxw(w[k],w) for k in ("open","close")}; bt=np.minimum(P["open"],P["close"]); bb=np.maximum(P["open"],P["close"]); c=pxw(w["close"],w)
    k1=[p for p in w["patterns"] if p["kind"]==1]
    if k1 and k1[0]["y1"] in ly:
        t=int(np.flatnonzero(ly==k1[0]["y1"])[0]); A["n"]+=1
        for side in ("both","by price side"):
            sc_n=[]; sc_s=[]
            for y in Y:
                top = (y < c[-1]) if side=="by price side" else None   # level above price -> resistance -> use body tops
                gs=[]
                for tp in ((True,False) if top is None else (top,)):
                    body=bt if tp else bb; g=(body-y) if tp else (y-body); gs.append(line_score(g,0))
                best=max(gs,key=lambda z:(z[1]))
                sc_n.append(max(z[0] for z in gs)); sc_s.append(best[1])
            A[(side,"touch clusters")]+= int(np.argmax(sc_n))==t; A[(side,"strength formula")]+= int(np.argmax(sc_s))==t
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]==p["y2"] and p["y1"] in ly:
            nB+=1; y=Y[int(np.flatnonzero(ly==p["y1"])[0])]; tp=p["kind"]==2; body=bt if tp else bb; g=(body-y) if tp else (y-body)
            i=int(np.flatnonzero(np.floor(X)==p["x1"])[0])
            for tol in (2,4,6,8):
                hits=np.flatnonzero(np.abs(g)<=tol); B[("x1 = first touch",tol)]+= len(hits)>0 and hits[0]==i
                B[("x1 = a touch",tol)]+= abs(g[i])<=tol
            B["bounces match"]+= len(gaps_for(g,i))==p["bounces"]
            firsts.append(g[i])
print("kind 1 windows on grid:", A["n"])
for k,v in A.items():
    if k!="n": print(f"  {k}: top-1 {v}/{A['n']} = {v/A['n']:.3f}")
print("flat kind 2/3 lines on grid:", nB)
for k,v in sorted(B.items(), key=str): print(f"  {k}: {v}/{nB} = {v/nB:.3f}")
print("  body gap at x1 quantiles", np.percentile(firsts,[10,25,50,75,90]).round(1))

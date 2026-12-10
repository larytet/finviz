"""Candidate generator (x = bar*600/199, body pivots) + strength proxy; recall and top-1 vs Finviz's strongest line per kind."""
import numpy as np, itertools, sys
from load import load_windows
from feats import px, X
W = [w for w in load_windows() if w["patterns"]]
COEF = None
def gaps_for(g, i0, tol=8, gap=8):
    hit=np.flatnonzero(np.abs(g[i0:])<=tol)+i0; reps=[]; last=-999; cl=[]
    for b in hit:
        if b-last>gap: cl.append([b])
        else: cl[-1].append(b)
        last=b
    return [min(c,key=lambda b:abs(g[b])) for c in cl]
def feat(g, reps, x1, y1, y2):
    t=X[np.array(reps)]; d=np.diff(t); segs=[g[a:b+1].max() for a,b in zip(reps[:-1],reps[1:])]
    L=600-x1; return [len(reps), np.log(d).sum(), np.sum(np.log(np.array(segs)+1)), np.log(L), abs(y2-y1)/L]
def candidates(w, kind, swing_k=2, max_cross=3, cross_px=3):
    o,c=px(w["open"],w),px(w["close"],w); res=kind==2
    body=np.minimum(o,c) if res else np.maximum(o,c)
    sgn=1 if res else -1
    piv=[i for i in range(200) if (body[i]==body[max(0,i-swing_k):i+swing_k+1].min() if res else body[i]==body[max(0,i-swing_k):i+swing_k+1].max())]
    out=[]
    for i,j in itertools.combinations(piv,2):
        if j-i<3: continue
        x1=np.floor(X[i]); y1=body[i]; a=(body[j]-body[i])/(X[j]-X[i]); ly=y1+a*(X-X[i])
        g=sgn*(body-ly); seg=g[i:-5]
        if (seg<-cross_px).sum()>max_cross: continue
        reps=gaps_for(g,i)
        if len(reps)<2: continue
        y2=y1+a*(600-X[i]); out.append((i, int(x1), y1, y2, reps, feat(g,reps,x1,y1,y2)))
    return out
def same(c, p): return abs(c[1]-p["x1"])<=6 and abs(c[3]-p["y2"])<=8
if __name__=="__main__":
    coef=np.array([11.817,-3.072,0.741,0.347,-0.757,-1.619])  # from explore_s7 linear fit
    scorers={"proxy":lambda f: coef@np.r_[1,f], "touches*len":lambda f: f[0]*np.exp(f[3]), "touches then len":lambda f: f[0]*1000+np.exp(f[3]), "len":lambda f: f[3]}
    for swing_k,max_cross in ((1,2),(2,2),(2,5),(3,3)):
        rec=tot=0; top={k:0 for k in scorers}; ncand=[]
        for w in W:
            for kind in (2,3):
                L=[p for p in w["patterns"] if p["kind"]==kind]
                if not L: continue
                best=max(L,key=lambda p:p["strength"]); C=candidates(w,kind,swing_k,max_cross); tot+=1; ncand.append(len(C))
                rec+=any(same(c,best) for c in C)
                for k,f in scorers.items():
                    if C: top[k]+=same(max(C,key=lambda c:f(c[5])),best)
        print(f"swing_k={swing_k} max_cross={max_cross}: candidates/kind median {np.median(ncand):.0f}; recall of strongest {rec}/{tot}={rec/tot:.3f}; top-1 " + " ".join(f"{k}={v/tot:.3f}" for k,v in top.items()), flush=True)

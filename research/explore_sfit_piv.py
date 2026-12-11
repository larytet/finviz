# Fit strength coefficients on detect's own matched lines (end to end, all sets)
import os, sys, glob, json, re, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp, evaluate as ev
B=os.path.expanduser("~/fvr/finviz_samples")
FE={}
orig=fp._line_strength
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm)
    if s is None: return s
    reps=fp.touch_clusters(gap,anchor,tol=fp.STRENGTH_TOUCH_TOL_PX,merge_bars=fp.STRENGTH_TOUCH_GAP_BARS)
    pv=fp._bounce_bars(gap,anchor,line.second)
    L=fp.CANVAS_WIDTH-fp.X[anchor]; sp=np.diff(fp.X[np.array(reps)])
    ex=np.array([max(gap[a:b+1].max(),0.0) for a,b in zip(reps[:-1],reps[1:])])/tm; tail=max(gap[reps[-1]:].max(),0.0)/tm
    sl=abs(line.original(fp.CANVAS_WIDTH)-line.original(fp.X[anchor]))/L
    FE[s]=[1,len(reps),np.log(sp).sum(),np.log1p(ex).sum(),math.log(L),sl,math.log1p(tail)]
    if len(pv)>=2:
        spv=np.diff(fp.X[np.array(pv)]); exv=np.array([max(gap[a:b+1].max(),0.0) for a,b in zip(pv[:-1],pv[1:])])/tm; tv=max(gap[pv[-1]:].max(),0.0)/tm
        FE[s]+= [len(pv),np.log(spv).sum(),np.log1p(exv).sum(),math.log1p(tv)]
    else: FE[s]+=[np.nan]*4
    return s
fp._line_strength=wrap
Xs=[];ys=[];sets=[]
for si,d in enumerate(["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]):
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        FE.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            m=[q for q in mine if q["kind"]==kind]; f=[q for q in w["patterns"] if q["kind"]==kind]
            if not m or not f: continue
            mt=[q for q in f if ev.same_line(m[0],q)]
            if mt and m[0]["strength"] in FE: Xs.append(FE[m[0]["strength"]]); ys.append(math.log(mt[0]["strength"])); sets.append(si)
X=np.array(Xs); y=np.array(ys); sets=np.array(sets)
ok=~np.isnan(X).any(1); X=X[ok]; y=y[ok]; sets=sets[ok]
def fit(cols,nm):
    A=X[:,cols]; c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c
    print(f"{nm:28s} R2 {1-r.var()/y.var():.4f} within x2 {np.mean(np.abs(r)<=math.log(2)):.3f} coefs {np.round(c,3).tolist()}")
print("n",len(y))
fit([0,1,2,3,4,5,6],"clusters (current)")
fit([0,7,8,9,4,5,10],"pivots")
fit([0,1,2,3,4,5,6,7,8,9,10],"both")
fit([0,7,2,3,4,5,6],"clusters but n=pivots")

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
    L=fp.CANVAS_WIDTH-fp.X[anchor]; sp=np.diff(fp.X[np.array(reps)])
    ex=np.array([max(gap[a:b+1].max(),0.0) for a,b in zip(reps[:-1],reps[1:])])/tm; tail=max(gap[reps[-1]:].max(),0.0)/tm
    sl=abs(line.original(fp.CANVAS_WIDTH)-line.original(fp.X[anchor]))/L
    FE[s]=[1,len(reps),np.log(sp).sum(),np.log1p(ex).sum(),math.log(L),sl,math.log1p(tail)]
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
old=np.array([10.185,-2.087,0.432,0.723,-0.674,-1.385,0.255])
c,*_=np.linalg.lstsq(X,y,rcond=None)
for nm,cc in (("exp195",old),("e2e fit",c)):
    r=y-X@cc; print(nm,np.round(cc,3).tolist(),"R2 %.3f"%(1-r.var()/y.var()),"within x2 all %.3f"%np.mean(np.abs(r)<=math.log(2)), "per set",[round(np.mean(np.abs(r[sets==s])<=math.log(2)),3) for s in range(4)], "n",len(y))

import os, sys, glob, json, re, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp, evaluate as ev
B=os.path.expanduser("~/fvr/finviz_samples")
FE={}; CTX={}
orig=fp._line_strength
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm)
    if s is None: return s
    pv=fp._bounce_bars(gap,anchor,line.second)
    if len(pv)<2: return s
    L=fp.CANVAS_WIDTH-fp.X[anchor]; sp=np.diff(fp.X[np.array(pv)]); sl=abs(line.original(fp.CANVAS_WIDTH)-line.original(fp.X[anchor]))/L
    exr=np.array([max(gap[a:b+1].max(),0.0) for a,b in zip(pv[:-1],pv[1:])]); tr=max(gap[pv[-1]:].max(),0.0)
    FE[s]=dict(reps=list(pv),anchor=anchor,n=len(pv),sld=np.log(sp).sum(),L=math.log(L),sl=sl,ex=exr,tail=tr,tm=tm,ctx=dict(CTX))
    return s
fp._line_strength=wrap
rows=[]
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        hr,lr=w["patternsMaxRange"],w["patternsMinRange"]; ppp=300/(hr-lr)
        h,l,c=(np.array(w[k][-200:]) for k in ("high","low","close"))
        tr_=np.maximum(h[1:],c[:-1])-np.minimum(l[1:],c[:-1])
        CTX.clear(); CTX.update(ppp=ppp,price=c[-1],atr14=tr_[-14:].mean()*ppp,atr=tr_.mean()*ppp,rng=(h-l).mean()*ppp,span=(h.max()-l.min())*ppp)
        FE.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            m=[q for q in mine if q["kind"]==kind]; f=[q for q in w["patterns"] if q["kind"]==kind]
            if not m or not f: continue
            mt=[q for q in f if ev.same_line(m[0],q)]
            if mt and m[0]["strength"] in FE: rows.append((math.log(mt[0]["strength"]),FE[m[0]["strength"]]))
y=np.array([r[0] for r in rows])
X_=np.arange(200)*600/199
base=lambda f:[1,f["n"],np.log(np.maximum(f["ex"],1)/f["tm"]).sum(),f["sld"],f["L"],f["sl"],math.log(max(f["tail"],1)),math.log(f["tm"])]
extra={"log span":lambda f:math.log(X_[f["reps"][-1]]-X_[f["reps"][0]]),"log after last":lambda f:math.log(600-X_[f["reps"][-1]]+1),
"log first offset":lambda f:math.log(X_[f["reps"][0]]-X_[f["anchor"]]+1),"bars after last":lambda f:(199-f["reps"][-1])/60,"log anchor x":lambda f:math.log(X_[f["anchor"]]+1)}
def fit(cols_fn,nm):
    A=np.array([cols_fn(f) for _,f in rows]); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; print(f"{nm:40s} R2 {1-r.var()/y.var():.4f}",np.round(c,3).tolist())
fit(base,"base")
for k,fn in extra.items(): fit(lambda f,fn=fn:base(f)+[fn(f)],"+ "+k)
fit(lambda f:[v for i,v in enumerate(base(f)) if i!=4]+[extra["log span"](f),extra["log after last"](f)],"L replaced by span + after-last")

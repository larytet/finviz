import os, sys, glob, json, re, math, numpy as np
sys.path.insert(0, os.path.expanduser("~/fvr/fvtop"))
import finviz_patterns as fp, evaluate as ev
B=os.path.expanduser("~/fvr/finviz_samples")
FE={}; CTX={}
orig=fp._line_strength
def ordmin(g,k):
    n=len(g); l=0
    while k-l-1>=0 and g[k-l-1]>=g[k]: l+=1
    r=0
    while k+r+1<n and g[k+r+1]>=g[k]: r+=1
    return l,r
def wrap(gap,line,anchor,tm):
    s=orig(gap,line,anchor,tm)
    if s is None: return s
    pv=fp._bounce_bars(gap,anchor,line.second)
    if len(pv)<2: return s
    sg=1 if line.kind==fp.KIND_RESISTANCE else -1; ly=line.original(fp.X)
    P=CTX["P"]; wick=sg*((P["low"] if sg==1 else P["high"])-ly)   # far wick: resistance -> low (largest y)
    far=sg*((np.maximum(P["open"],P["close"]) if sg==1 else np.minimum(P["open"],P["close"]))-ly)
    clo=sg*(P["close"]-ly)
    L=fp.CANVAS_WIDTH-fp.X[anchor]; sp=np.diff(fp.X[np.array(pv)]); sl=abs(line.original(fp.CANVAS_WIDTH)-line.original(fp.X[anchor]))/L
    def ex(series): return np.array([max(series[a:b+1].max(),1.0) for a,b in zip(pv[:-1],pv[1:])])
    tail=max(gap[pv[-1]:].max(),1.0)
    ords=[min(ordmin(gap,k)) for k in pv]
    FE[s]=dict(n=len(pv),sld=np.log(sp).sum(),L=math.log(L),sl=sl,tm=tm,tail=tail,ex_body=ex(gap),ex_far=ex(far),ex_wick=ex(wick),ex_close=ex(clo),
               close=np.log1p(np.abs(gap[pv])).sum(),ordsum=np.log1p(np.minimum(ords,200)).sum(),after=(199-pv[-1])/60)
    return s
fp._line_strength=wrap
rows=[]
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        hr,lr=w["patternsMaxRange"],w["patternsMinRange"]
        CTX["P"]={k:(hr-np.array(w[k][-200:],float))*300/(hr-lr) for k in ("open","high","low","close")}
        FE.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            m=[q for q in mine if q["kind"]==kind]; f=[q for q in w["patterns"] if q["kind"]==kind]
            if not m or not f: continue
            mt=[q for q in f if ev.same_line(m[0],q)]
            if mt and m[0]["strength"] in FE: rows.append((math.log(mt[0]["strength"]),FE[m[0]["strength"]]))
y=np.array([r[0] for r in rows]); print("n",len(y))
def fit(fn,nm):
    A=np.array([fn(f) for _,f in rows]); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; print(f"{nm:34s} R2 {1-r.var()/y.var():.4f}",np.round(c[-3:],3).tolist())
base=lambda f,e="ex_body":[1,f["n"],np.log(f[e]/f["tm"]).sum(),f["sld"],f["L"],f["sl"],math.log(f["tail"]),math.log(f["tm"])]
fit(base,"base (body excursions)")
for e in ("ex_far","ex_wick","ex_close"): fit(lambda f,e=e:base(f,e),"excursions from "+e)
fit(lambda f:base(f)+[f["close"]],"+ sum log(1+|touch gap|)")
fit(lambda f:base(f)+[f["ordsum"]],"+ sum log(1+pivot order)")
fit(lambda f:base(f)+[f["after"]],"+ bars after last pivot")
fit(lambda f:base(f)+[f["close"],f["ordsum"],f["after"]],"+ all three")
A=np.array([base(f)+[f["close"],f["ordsum"],f["after"]] for _,f in rows]); c,*_=np.linalg.lstsq(A,y,rcond=None)
print("FULL", dict(zip(["c0","n","sum log e/v (free)","sum log d","log L","slope","log t","log v","sum log1p|g|","sum log1p order","after/60"],np.round(c,3))))
# constrained: e exponent 1, d exponent 0.5
off=A[:,2]*1+A[:,3]*0.5; A2=np.delete(A,[2,3],axis=1); c2,*_=np.linalg.lstsq(A2,y-off,rcond=None); r=y-off-A2@c2
print("CONSTRAINED R2 %.4f"%(1-r.var()/y.var()), dict(zip(["c0","n","log L","slope","log t","log v","sum log1p|g|","sum log1p order","after/60"],np.round(c2,3))))

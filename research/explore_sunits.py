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
    FE[s]=dict(n=len(pv),sld=np.log(sp).sum(),L=math.log(L),sl=sl,ex=exr,tail=tr,tm=tm,ctx=dict(CTX))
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
y=np.array([r[0] for r in rows]); print("n",len(y))
def test(nm,unit):
    A=[]
    for _,f in rows:
        u=unit(f); A.append([1,f["n"],f["sld"],np.log1p(f["ex"]/u).sum(),f["L"],f["sl"],math.log1p(f["tail"]/u)])
    A=np.array(A); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; print(f"{nm:20s} R2 {1-r.var()/y.var():.4f}")
test("v (current)",lambda f:f["tm"])
test("px",lambda f:1.0)
test("px/10",lambda f:10.0)
test("atr14",lambda f:f["ctx"]["atr14"])
test("atr200",lambda f:f["ctx"]["atr"])
test("pct of price",lambda f:f["ctx"]["price"]*f["ctx"]["ppp"]/100)
test("span/100",lambda f:f["ctx"]["span"]/100)
test("2v",lambda f:2*f["tm"]); test("0.5v",lambda f:0.5*f["tm"])
A=[]
for _,f in rows: A.append([1,f["n"],f["sld"],np.log(f["ex"]/f["tm"]+1e-3).sum(),f["L"],f["sl"],math.log(f["tail"]/f["tm"]+1e-3)])
A=np.array(A); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; print("log e (no 1+)",1-r.var()/y.var())
print("tail==0 share",np.mean([f["tail"]<=0 for _,f in rows]),"any ex==0",np.mean([np.any(f["ex"]<=0) for _,f in rows]))
A=[]
for _,f in rows:
    t=max(f["tail"],1.0); e=np.maximum(f["ex"],1.0)
    A.append([1,f["n"],f["sld"],np.log(e).sum(),(f["n"]-1)*math.log(f["tm"]),f["L"],f["sl"],math.log(t),math.log(f["tm"])])
A=np.array(A); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c
print("pure log px: R2 %.4f"%(1-r.var()/y.var()), dict(zip(["c","n","sum log d","sum log e","(n-1)log v","log L","slope","log t","log v"],np.round(c,3))))
F=np.array([[f["n"],f["sld"],np.log(np.maximum(f["ex"],1)).sum(),(f["n"]-1)*math.log(f["tm"]),f["L"],f["sl"],math.log(max(f["tail"],1)),math.log(f["tm"])] for _,f in rows])
names=["n","sumlogd","sumloge","(n-1)logv","logL","slope","logt","logv"]
def constrained(fixed):
    off=np.zeros(len(y)); free=[]
    for k,nm in enumerate(names):
        if nm in fixed: off+=fixed[nm]*F[:,k]
        else: free.append(k)
    A=np.c_[np.ones(len(y)),F[:,free]]; c,*_=np.linalg.lstsq(A,y-off,rcond=None); r=y-off-A@c
    return 1-r.var()/y.var(), dict(zip(["c"]+[names[k] for k in free],np.round(c,3)))
for fx in ({},{"sumloge":1},{"sumloge":1,"(n-1)logv":-1},{"sumloge":1,"(n-1)logv":-1,"sumlogd":0.5},{"sumloge":1,"(n-1)logv":-1,"sumlogd":0.5,"logL":-1},{"sumloge":1,"(n-1)logv":-1,"sumlogd":0.5,"logt":0.5},{"sumloge":1,"(n-1)logv":-1,"logt":0.5,"logv":-0.5}):
    r2,c=constrained(fx); print(f"{str(fx):95s} R2 {r2:.4f}  free {c}")

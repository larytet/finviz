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
               close=np.log1p(np.abs(gap[pv])).sum(),lc=float(gap[-1]),mg=float(gap[anchor:].max()),bey=float(np.clip(-gap[anchor:],0,None).sum()),ca=int((gap[line.second+1:]<-3).sum()),lastvol=CTX["lastvol"],dc=float(sg*(CTX["P"]["close"][-1]-line.original(600.0))),dl=float(gap[-1]),ordsum=np.log1p(np.minimum(ords,200)).sum(),after=(199-pv[-1])/60)
    return s
fp._line_strength=wrap
rows=[]
for d in ["","new_2026-12-10","new_2026-12-10b","new_2026-12-10c"]:
    for p in sorted(glob.glob(os.path.join(B,d,"*.json"))):
        if re.search(r"_(b\d+|t\d+)\.json$",p): continue
        w=json.load(open(p))
        if "_error" in w or len(w.get("close",[]))!=200 or not w.get("patterns"): continue
        hr,lr=w["patternsMaxRange"],w["patternsMinRange"]
        CTX["P"]={k:(hr-np.array(w[k][-200:],float))*300/(hr-lr) for k in ("open","high","low","close")}; _v=np.array(w["volume"][-200:],float)+1; CTX["lastvol"]=math.log(_v[-1]/_v[:-1].mean())
        FE.clear(); mine=fp.detect(w["open"],w["high"],w["low"],w["close"])
        for kind in (2,3):
            m=[q for q in mine if q["kind"]==kind]; f=[q for q in w["patterns"] if q["kind"]==kind]
            if not m or not f: continue
            mt=[q for q in f if ev.same_line(m[0],q)]
            if mt and m[0]["strength"] in FE: rows.append((math.log(mt[0]["strength"]),dict(FE[m[0]["strength"]],set=d)))
y=np.array([r[0] for r in rows]); print("n",len(y))
def fit(fn,nm):
    A=np.array([fn(f) for _,f in rows]); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; print(f"{nm:34s} R2 {1-r.var()/y.var():.4f}",np.round(c[-3:],3).tolist())
base=lambda f,e="ex_body":[1,f["n"],np.log(f[e]/f["tm"]).sum(),f["sld"],f["L"],f["sl"],math.log(f["tail"]),math.log(f["tm"])]
full=lambda f:base(f)+[f["close"],f["ordsum"],f["after"]]
fit(full,"current (exp 216)")
fit(lambda f:full(f)+[f["lc"]],"+ last close gap (px)")
fit(lambda f:full(f)+[f["lc"]/f["tm"]],"+ last close gap / v")
fit(lambda f:full(f)+[math.log(max(f["lc"],1))],"+ log max(last close gap,1)")
fit(lambda f:full(f)+[math.log(max(f["mg"],1))],"+ log max excursion")
fit(lambda f:full(f)+[math.log(max(f["mg"],1)),f["lc"]/f["tm"]],"+ both")
fit(lambda f:full(f)+[math.log(max(f["mg"],1)),math.log(max(f["lc"],1)),float(f["lc"]<0)],"+ log mg, log lc, broken flag")
A=np.array([full(f)+[math.log(max(f["mg"],1)),math.log(max(f["lc"],1)),float(f["lc"]<0)] for _,f in rows]); c,*_=np.linalg.lstsq(A,y,rcond=None); print(np.round(c,3).tolist())
cur=lambda f:full(f)+[math.log(max(f["mg"],1)),f["lc"]/f["tm"]]
def r2(fn):
    A=np.array([fn(f) for _,f in rows]); c,*_=np.linalg.lstsq(A,y,rcond=None); r=y-A@c; return 1-r.var()/y.var(), c[-1]
print("exp 218 free %.4f"%r2(cur)[0])
base_nolc=lambda f:full(f)+[math.log(max(f["mg"],1))]
for nm,fn in (("signed last body gap / v (current)",lambda f:base_nolc(f)+[f["lc"]/f["tm"]]),
              ("|last body gap| / v",lambda f:base_nolc(f)+[abs(f["lc"])/f["tm"]]),
              ("signed close distance / v",lambda f:base_nolc(f)+[f["dc"]/f["tm"]]),
              ("|close distance| / v",lambda f:base_nolc(f)+[abs(f["dc"])/f["tm"]]),
              ("|close distance| / v + signed",lambda f:base_nolc(f)+[abs(f["dc"])/f["tm"],f["dc"]/f["tm"]]),
              ("none",base_nolc)):
    print(f"{nm:36s} R2 %.4f coef %.3f"%r2(fn))

import json, os, glob, numpy as np, sys, collections
from fractions import Fraction
B=os.path.expanduser("~/fvr/finviz_samples")
X=np.arange(200)*600/199
def counts(w,p):
    hr,lr=w["patternsMaxRange"],w["patternsMinRange"]; sc=300/(hr-lr)
    o,h,l,c=(np.array(w[k][-200:],float) for k in ("open","high","low","close"))
    y=lambda v:(hr-v)*sc
    O,H,L,C=y(o),y(h),y(l),y(c); top=np.minimum(O,C); bot=np.maximum(O,C)
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]) if p["kind"]!=1 else 0
    line=p["y1"]+(p["y2"]-p["y1"])*(X-p["x1"])/(600-p["x1"]) if p["kind"]!=1 else np.full(200,float(p["y1"]))
    lc=C[-1]; out={}
    for nm,s in (("C",C),("O",O),("H",H),("L",L),("top",top),("bot",bot)):
        for rng,sl in (("all",slice(0,200)),("all199",slice(0,199)),("fromi",slice(i,200)),("fromi199",slice(i,199))):
            ss=s[sl]; ln=line[sl]
            out[f"{nm}<lc {rng}"]=int(np.sum(ss<lc)); out[f"{nm}>lc {rng}"]=int(np.sum(ss>lc))
            lo,hi=min(lc,ln.mean()),max(lc,ln.mean())
            out[f"{nm} between lc-line {rng}"]=int(np.sum((ss>np.minimum(lc,ln))&(ss<np.maximum(lc,ln))))
    v=np.array(w["volume"][-200:],float); lv=v[-1]
    for rng,sl in (("all",slice(0,200)),("all199",slice(0,199)),("fromi",slice(i,200)),("fromi199",slice(i,199)),("toi",slice(0,i+1))):
        vv=v[sl]; out[f"v<lv {rng}"]=int(np.sum(vv<lv)); out[f"v<=lv {rng}"]=int(np.sum(vv<=lv)); out[f"v>lv {rng}"]=int(np.sum(vv>lv)); out[f"v>=lv {rng}"]=int(np.sum(vv>=lv))
        out[f"v>mean {rng}"]=int(np.sum(vv>vv.mean()))
    out["floor lc"]=int(np.floor(lc)); out["round lc"]=int(round(lc)); out["dist floor"]=int(abs(np.floor(lc)-line[-1])); out["dist round"]=int(round(abs(lc-line[-1])))
    out["300-floor lc"]=300-int(np.floor(lc))
    return out
hits=collections.Counter(); tot=0
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
        if not m or pa["kind"]>3: continue
        r=m[0]["strength"]/pa["strength"]
        if abs(r-1)<1e-9: continue
        tot+=1; ca,cb=counts(a,pa),counts(b,pa)
        for k in ca:
            for form,val in (("n2/n1",cb[k]/ca[k] if ca[k] else None),("n1/n2",ca[k]/cb[k] if cb[k] else None)):
                if val and abs(val/r-1)<1e-5: hits[(k,form)]+=1
print("lines",tot)
for k,v in hits.most_common(25): print(v,k)

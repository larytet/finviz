import json, os, glob, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
X=np.arange(200)*600/199
res={}
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    hr,lr=a["patternsMaxRange"],a["patternsMinRange"]; sc=300/(hr-lr); pr=lambda y: hr-y/sc
    o,h,l,c=(np.array(a[k][-200:]) for k in ("open","high","low","close")); P=c[-1]
    rows=[]
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
        if not m or pa["kind"]>3: continue
        r=m[0]["strength"]/pa["strength"]
        if abs(r-1)<1e-9: continue
        k=pa["kind"]; Lend=pr(pa["y2"]); Lanc=pr(pa["y1"])
        top=np.maximum(o,c); bot=np.minimum(o,c)
        Q={"P-line end":P-Lend,"P-anchor":P-Lanc,"P-max high":P-h.max(),"P-min low":P-l.min(),"P-max body":P-top.max(),"P-min body":P-bot.min(),"P-prev close":P-c[-2],"P-mean close":P-c.mean(),"P":P}
        rows.append((k,pa["y2"],r,{n:q*(r-1) for n,q in Q.items()}, {n:q*(1/r-1) for n,q in Q.items()}))
    if not rows: continue
    print(f"== {t} served dP {b['close'][-1]-P:+.4f}")
    for n in rows[0][3]:
        d1=[x[3][n] for x in rows]; d2=[x[4][n] for x in rows]
        print(f"   {n:13s} S~Q: dP " + " ".join(f"{v:+.4f}" for v in d1) + "   | S~1/Q: dP " + " ".join(f"{v:+.4f}" for v in d2))

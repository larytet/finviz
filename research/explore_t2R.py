import json, os, glob, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
X=np.arange(200)*600/199
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; a=json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")); b=json.load(open(p2))
    c1,c2=a["close"][-1],b["close"][-1]
    if abs(c1-c2)<1e-9: continue
    hr,lr=a["patternsMaxRange"],a["patternsMinRange"]; sc=300/(hr-lr)
    print(f"== {t} close {c1} -> {c2}")
    O={k:np.array(a[k][-200:]) for k in ("open","high","low","close")}
    for pa in a["patterns"]:
        m=[pb for pb in b["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
        if not m or pa["kind"]>3: continue
        r=m[0]["strength"]/pa["strength"]
        if abs(r-1)<1e-9: continue
        RA=(r*c1-c2)/(r-1); RB=(c1-r*c2)/(1-r)
        out=[]
        for nm,R in (("S~(c-R)",RA),("S~1/(c-R)",RB)):
            hits=[(k,f) for f in O for k in range(200) if abs(O[f][k]-R)<=2e-3*max(1,abs(R))/100]
            out.append(f"{nm}: R={R:.4f} (y {(hr-R)*sc:.1f}) bars {hits[:4]}")
        lvl=hr-pa["y2"]/sc; lvl1=hr-pa["y1"]/sc
        print(f"   kind {pa['kind']} x1 {pa['x1']} y1 {pa['y1']} y2 {pa['y2']} (price at y2 {lvl:.3f}, y1 {lvl1:.3f})  "+" | ".join(out))

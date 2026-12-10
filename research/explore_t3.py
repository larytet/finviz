import json, os, glob, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples")
for p2 in sorted(glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")):
    t=os.path.basename(p2)[6:-8]; W=[json.load(open(B+f"/daily_{t}.json")),json.load(open(B+f"/new_2026-12-10/daily_{t}_b1000.json")),json.load(open(p2))]
    if any(W[0][k][-200:-1]!=W[1][k][-200:-1] for k in ("open","high","low","close")): print(t,"prev bars differ"); continue
    hr,lr=W[1]["patternsMaxRange"],W[1]["patternsMinRange"]
    if (W[0]["patternsMaxRange"],W[0]["patternsMinRange"])!=(hr,lr): print(t,"range differs"); continue
    lb=[{k:w[k][-1] for k in ("open","high","low","close","volume")} for w in W]
    print(f"== {t} last bars: "+" | ".join(f"o{d['open']} h{d['high']} l{d['low']} c{d['close']} v{d['volume']}" for d in lb))
    for pa in W[1]["patterns"]:
        if pa["kind"]>3: continue
        S=[]
        for w in W:
            m=[pb for pb in w["patterns"] if pb["kind"]==pa["kind"] and all(pb[k]==pa[k] for k in ("x1","y1","x2","y2"))]
            S.append(m[0]["strength"] if m else None)
        if None in S: continue
        c=np.array([d["close"] for d in lb]); s=np.array(S)
        # fit S = a*(c-R): linear in c -> check collinearity
        A=np.c_[c,np.ones(3)]; coef,res,_,_=np.linalg.lstsq(A,s,rcond=None); lin=np.abs(A@coef-s).max()/s.mean()
        coef2,_,_,_=np.linalg.lstsq(A,1/s,rcond=None); inv=np.abs(A@coef2-1/s).max()*s.mean()
        print(f"   kind {pa['kind']} y2 {pa['y2']} S {np.round(s,3).tolist()}  lin resid {lin:.1e} (R={-coef[1]/coef[0]:.4f})  inv resid {inv:.1e} (R={-coef2[1]/coef2[0]:.4f})")

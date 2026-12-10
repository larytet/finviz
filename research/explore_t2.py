"""Three snapshots of the same 20 tickers on one day: t0 = ../daily_T.json, t1 = new_2026-12-10/daily_T_b1000.json (last 200 bars), t2 = new_2026-12-10b/daily_T_t2.json.
For lines with identical geometry and bounces across a pair of snapshots, relate the strength ratio to changes of today's bar."""
import json, os, glob, itertools, numpy as np, sys
sys.path.insert(0, os.path.expanduser("~/fvr/finviz-research"))
import finviz_patterns as fp
B=os.path.expanduser("~/fvr/finviz_samples")
def J(p):
    if not os.path.exists(p): return None
    d=json.load(open(p)); return None if "_error" in d else d
def cut(d):
    if d is None: return None
    d=dict(d)
    for k in ("open","high","low","close","volume","date"): d[k]=d[k][-200:]
    return d
X=np.arange(200)*600/199
tick=sorted({os.path.basename(p).split("_")[1] for p in glob.glob(B+"/new_2026-12-10b/daily_*_t2.json")})
rows=[]; info=[]
for t in tick:
    S=[J(f"{B}/daily_{t}.json"), cut(J(f"{B}/new_2026-12-10/daily_{t}_b1000.json")), J(f"{B}/new_2026-12-10b/daily_{t}_t2.json")]
    S=[s for s in S if s and len(s["close"])==200]
    info.append((t, [ (s["date"][-1], round(s["close"][-1],3), int(s["volume"][-1])) for s in S]))
    for a,b in itertools.combinations(S,2):
        if a["date"][-1]!=b["date"][-1] or any(abs(x-y)>1e-9 for x,y in zip(a["close"][:-1],b["close"][:-1])): continue
        def frame(d):
            o,h,l,c=(np.array(d[k],float) for k in ("open","high","low","close")); lo,hi=fp.nice_range(h.max(),l.min()); f=lambda v:(hi-v)*300/(hi-lo)
            return f(o),f(h),f(l),f(c),float(d["volume"][-1]), (lo,hi)
        Fa,Fb=frame(a),frame(b)
        if Fa[5]!=Fb[5]: continue
        for pa in a["patterns"]:
            for pb in b["patterns"]:
                if pa["kind"]==pb["kind"]<=3 and (pa["x1"],pa["y1"],pa["y2"],pa["bounces"])==(pb["x1"],pb["y1"],pb["y2"],pb["bounces"]):
                    ly=pa["y1"]+0.5+(pa["y2"]-pa["y1"])*(600-pa["x1"])/(600-pa["x1"]) if pa["kind"]==1 else pa["y1"]+0.5+(pa["y2"]-pa["y1"])/(600-pa["x1"])*(X[-1]-pa["x1"])
                    sg=1 if pa["kind"]==2 else -1
                    if pa["kind"]==1: sg=1 if Fa[3][-1]>ly else -1
                    def f(F): o,h,l,c,v,_=F; return dict(gc=sg*(c[-1]-ly), go=sg*(o[-1]-ly), gh=sg*(h[-1]-ly), gl=sg*(l[-1]-ly), rng=l[-1]-h[-1], lv=np.log(v+1), absgc=abs(c[-1]-ly))
                    fa,fb=f(Fa),f(Fb); rows.append((np.log(pb["strength"]/pa["strength"]), {k:fb[k]-fa[k] for k in fa}, pa["kind"], t))
for i in info: print(i)
y=np.array([r[0] for r in rows]); print("pairs of identical lines:", len(y), " log-ratio std", y.std().round(3), " share |ratio-1|<0.1%:", np.mean(np.abs(y)<1e-3).round(3))
for k in rows[0][1]:
    x=np.array([r[1][k] for r in rows]); print(f"  corr dlogS vs d{k:6s} {np.corrcoef(x,y)[0,1]:+.3f}")

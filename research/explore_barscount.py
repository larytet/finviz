"""Same ticker, barsCount 100/200/300/500/1000: do patterns (kinds, x/y, strength, bounces) change with the requested history?"""
import json, glob, os, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples"); N=B+"/new_2026-12-10"
tick=sorted({os.path.basename(p).split("_")[1] for p in glob.glob(N+"/daily_*_b*.json")})
def load(t,n):
    p=f"{B}/daily_{t}.json" if n==200 else f"{N}/daily_{t}_b{n}.json"
    if not os.path.exists(p): return None
    d=json.load(open(p)); return None if "_error" in d else d
for t in tick:
    print(f"=== {t}")
    for n in (100,200,300,500,1000):
        d=load(t,n)
        if d is None: print(f"  b{n}: missing/error"); continue
        P=[(p["kind"],p["x1"],p["y1"],p["x2"],p["y2"],round(p["strength"],1),p["bounces"],p["status"]) for p in d["patterns"] if p["kind"]<=3]
        print(f"  b{n:4d}: bars={len(d['close'])} range={d['patternsMinRange']}-{d['patternsMaxRange']} last={d['date'][-1]} fetched={d.get('_fetched_at_utc','?')} lines={P}")

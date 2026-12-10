exec(open("explore_t2sel.py").read().split("import collections")[0])
for t in ("FDX","MRK"):
    for s in (J(f"{B}/daily_{t}.json"), J(f"{B}/new_2026-12-10b/daily_{t}_t2.json")):
        print(t, s["close"][-1])
        for p in s["patterns"]: print("   ", {k:v for k,v in p.items() if k in ("kind","x1","y1","x2","y2","x3","y3","x4","y4","strength","bounces","status")})

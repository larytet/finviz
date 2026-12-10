import json, glob, os, numpy as np
B=os.path.expanduser("~/fvr/finviz_samples"); N=B+"/new_2026-12-10"
tick=sorted({os.path.basename(p).split("_")[1] for p in glob.glob(N+"/daily_*_b*.json")})
def J(p): d=json.load(open(p)); return None if "_error" in d else d
for t in tick:
    e=J(f"{B}/daily_{t}.json"); l=J(f"{N}/daily_{t}_b1000.json")
    if not (e and l) or l["date"][-1]!=e["date"][-1]: continue
    out=[]
    for k in ("open","high","low","close","volume"):
        a=np.array(e[k],float); b=np.array(l[k][-200:],float); d=np.flatnonzero(np.abs(a-b)>1e-9)
        out.append(f"{k}: {len(d)} bars differ" + (f" (idx {d[:5].tolist()}{'...' if len(d)>5 else ''}, max rel {np.max(np.abs(a[d]-b[d])/np.abs(a[d]).clip(1e-9)):.2e})" if len(d) else ""))
    dd=np.array(e["date"])!=np.array(l["date"][-200:])
    print(t, "| dates differ:", dd.sum(), "|", "; ".join(out))

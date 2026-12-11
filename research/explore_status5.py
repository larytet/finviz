import numpy as np, collections
exec(open("explore_status.py").read().split('print("n"')[0])
from rules import original_lines
R=collections.defaultdict(list); E=[]
for r in rows:
    p,w=r[6],r[7]
    if p["y1"]!=p["y2"]: continue
    sg=1 if p["kind"]==2 else -1; P={k:pxw(w[k],w) for k in ("open","close")}
    body=np.minimum(P["open"],P["close"]) if sg==1 else np.maximum(P["open"],P["close"])
    i=int(np.flatnonzero(np.floor(X)==p["x1"])[0]); c=P["close"][-1]
    R["level"].append(st(sg*(c-p["y2"]))==r[0]); R["anchor body"].append(st(sg*(c-body[i]))==r[0])
    # second point: most recent body pivot within 8px of level
    near=[k for k in range(i+5,200) if abs(body[k]-p["y2"])<=8]
    if near: R["latest near body"].append(st(sg*(c-body[near[-1]]))==r[0])
    if st(sg*(c-p["y2"]))!=r[0]: E.append((r[0],round(sg*(c-p["y2"]),1),round(sg*(c-body[i]),1),p["y2"],round(body[i],1)))
for k,v in R.items(): print(f"{k:16s} n {len(v):4d} acc {np.mean(v):.4f}")
for e in E: print(e)

import numpy as np, collections
exec(open("explore_status.py").read().split('print("n"')[0])
from rules import original_lines
R=collections.defaultdict(list)
for r in rows:
    p,w=r[6],r[7]
    ch=any(q["kind"] in (9,10,11) and ((q["x1"],q["y1"])==(p["x1"],p["y1"]) or (q["x3"],q["y3"])==(p["x1"],p["y1"])) for q in w["patterns"])
    ok=st(r[1])==r[0]; R["channel" if ch else "not channel"].append(ok); R["flat" if p["y1"]==p["y2"] else "sloped"].append(ok)
    O=original_lines(w); x0,y0,b=O[id(p)]; ye=y0+b*(600-x0); sg=1 if p["kind"]==2 else -1
    c=pxw(w["close"],w)[-1]
    R["orig line end"].append(st(sg*(c-ye))==r[0]); R["orig floor"].append(st(sg*(c-np.floor(ye+1e-9)))==r[0])
    R["drawn"].append(ok)
for k,v in R.items(): print(f"{k:14s} n {len(v):5d} acc {np.mean(v):.4f}")

import numpy as np
from load import load_windows
W = [w for w in load_windows() if w["patterns"]]
for w in W:
    k1=[p for p in w["patterns"] if p["kind"]==1]
    for p in w["patterns"]:
        if p["kind"] in (2,3) and p["y1"]==p["y2"] and k1 and k1[0]["y1"]==p["y1"]:
            print(f"{w['ticker']:6s} y={p['y1']:3d} k{p['kind']} x1={p['x1']:3d} b={p['bounces']} S_line={p['strength']:10.1f}  S_k1={k1[0]['strength']:10.1f} ratio={k1[0]['strength']/p['strength']:.3f}")

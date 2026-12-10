import numpy as np, math
from hz_common import windows
from rules import nice_unit
for w in windows():
    M,m=w["patternsMaxRange"],w["patternsMinRange"]; U=nice_unit(max(w["high"]),min(w["low"])); pp=(M-m)/300; k=round((M-m)/U)
    if k>7: continue
    for p in w["patterns"]:
        if not (p["kind"]==1 or (p["kind"] in (2,3) and p["y1"]==p["y2"])): continue
        lo,hi=M-(p["y1"]+1)*pp, M-p["y1"]*pp
        if math.floor((M-round(((lo+hi)/2)/(U/2))*U/2)/pp+1e-9)==p["y1"]: continue
        print(f"{w['ticker']:6s} k{p['kind']} canvas {m}-{M} U={U:g} k={k} y={p['y1']} price in [{lo:.4f},{hi:.4f}]  in half-steps {(lo/(U/2)):.3f}-{(hi/(U/2)):.3f}  close {w['close'][-1]:.3f}")
